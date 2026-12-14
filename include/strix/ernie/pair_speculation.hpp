#pragma once

#include "strix/ernie/pair_session.hpp"
#include "strix/exec/route_counters.hpp"
#include "strix/pair/lane_overlap.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"

#include <chrono>
#include <concepts>
#include <functional>
#include <map>
#include <string>

namespace strix::ernie::pair {

// One resident pair slot. The shared cohort owns verify/commit and drives LaneSpeculator.
template <class Device, class Link>
class PairSlot {
public:
    PairSlot(Device& device, Link& link, const LeadRequest& request, bool model,
             std::optional<std::uint32_t> cohort_lane = {})
        : device_(device), link_(link), request_(request), model_requested_(model), cohort_lane_(cohort_lane) {}

    void allocate_slots(std::uint32_t) {}
    [[nodiscard]] std::uint32_t max_slot_window() const { return kVerifyRows; }
    [[nodiscard]] std::uint32_t max_slot_window(std::uint32_t) const { return verify_room(position_); }
    [[nodiscard]] bool model_ready() const { return model_ready_ && live_; }

    [[nodiscard]] static constexpr const char* prefill_group_refusal() noexcept {
        return "ernie-pair-single-prompt-executor";
    }

    std::uint32_t prefill_slot_first(std::uint32_t, std::span<const std::uint32_t> prompt, bool first) {
        if (!first) throw std::logic_error("ernie pair: prompt must use the layer pipeline as one call");
        return open_prompt(prompt, 0U);
    }
    // Prefix reuse of a cohort lane (CohortOp::resume, negotiated in agree_cohort): both ranks still hold the first
    // `retained` rows of this lane from its previous request (the same tokens, ResidentSlots certifies them); the lead
    // rewinds its lane there, the follower checks the rows against its own record and rewinds, and only `suffix` (the
    // prompt rows from `retained` on) runs through the prompt pipeline, at position `retained`.
    std::uint32_t resume_slot_first(std::span<const std::uint32_t> suffix, std::uint32_t retained) {
        if (!cohort_lane_ || retained == 0U || retained % kPoolRows != 0U || suffix.empty())
            throw std::logic_error("ernie pair: invalid prefix resume");
        return open_prompt(suffix, retained);
    }
    // KV rows this lane holds on both ranks (the prompt, then every committed decode row).
    [[nodiscard]] std::uint32_t committed_rows() const noexcept { return opened_ ? position_ : 0U; }

private:
    std::uint32_t open_prompt(std::span<const std::uint32_t> prompt, std::uint32_t base) {
        final_.clear();
        if (base != 0U) device_.rewind(base);
        else device_.reset();
        position_ = base + static_cast<std::uint32_t>(prompt.size());
        const auto limit = std::min(request_.max_tokens, request_.context - position_);
        end_ = position_ + limit;
        const auto flags = kSpeculate | (model_requested_ ? kModel : 0U) | (scores_ ? kSample : 0U);
        started_ = true;
        if (base != 0U) {
            send_value(link_, CohortCommand{CohortOp::resume, *cohort_lane_});
            send_value(link_, ResumeHeader{base});
        } else if (cohort_lane_) {
            send_value(link_, CohortCommand{CohortOp::open, *cohort_lane_});
        }
        send_value(link_, RequestHeader{kRequestProtocol, position_, limit, request_.chat, flags, request_.window});
        link_.send(std::as_bytes(prompt));
        (void)prefill_prompt(device_, link_, 0U, prompt, request_.window, request_.chat, base);
        std::uint32_t id = 0;
        receive_value(link_, id);
        if (model_requested_) {
            std::uint32_t ready = 0;
            receive_value(link_, ready);
            model_ready_ = ready != 0U;
        }
        if (scores_) {
            receive_scores(link_, final_);
            vocab_ = static_cast<std::uint32_t>(final_.size());
        }
        live_ = model_ready_;
        opened_ = true;
        return id;
    }

public:
    void stage_slot_window(std::uint32_t, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top,
                           bool read_scores = false) {
        if (ids.size() != top.size()) throw std::logic_error("ernie pair: verify ids and top differ");
        issue_window(ids, read_scores);
        receive_window(top);
        if (read_scores && final_.size() != ids.size() * vocab_)
            throw std::logic_error("ernie pair: follower did not return every verify row");
    }
    // One-row decode split for strix/pair/lane_overlap.hpp: issue_decode runs stage 0 and sends the row, finish_decode
    // takes the last stage's id and commits the row. decode_slots = issue_decode + finish_decode.
    void issue_decode(std::span<const std::uint32_t> ids) {
        if (ids.size() != 1U) throw std::logic_error("ernie pair: a decode step is one row");
        issue_window(ids);
    }
    void finish_decode(std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        if (ids.size() != 1U || top.size() != 1U) throw std::logic_error("ernie pair: a decode step is one row");
        receive_window(top);
        commit_slot_window(0U, ids, 1U);
    }
    // Another lane may run between this lane's issue_decode and finish_decode: the commit of a whole one-row window is
    // host bookkeeping on both ranks, and the reply is one id. Not for a sampled lane (the reply carries the scores)
    // nor a lane that feeds the model drafter (the follower's draft.keep reads the last forward's rows).
    [[nodiscard]] bool decode_overlappable() const { return !scores_ && !live_; }
    // The packed decode round replies to this lane with its id only (no score frame), so the reply may stay unread while
    // the lead still sends the other cohort's seam. The follower advances a live lane's drafter inside the round, so a
    // live lane needs nothing more in a packed round.
    [[nodiscard]] bool decode_reply_small() const { return !scores_; }
    [[nodiscard]] std::uint32_t decode_frontier(std::uint32_t rows = 1U) const {
        if (!opened_ || position_ >= end_ - 1U || rows > verify_room(position_) || rows > end_ - 1U - position_)
            throw std::logic_error("ernie pair: decode round exceeds a lane's frontier");
        return position_;
    }
    void receive_group_scores() {
        final_.clear();
        if (scores_) receive_scores(link_, final_);
    }
    void finish_group_decode() {
        receive_group_scores();
        ++position_;
    }
    void commit_group_window(std::uint32_t rows, std::uint32_t keep) {
        if (keep < rows) {
            final_.clear();
            device_.rewind(position_ + keep);
        }
        position_ += keep;
    }

private:
    void issue_window(std::span<const std::uint32_t> ids, bool read_scores = false) {
        if (ids.empty() || ids.size() > verify_room(position_))
            throw std::logic_error("ernie pair: verify outside compressor group");
        if (read_scores && !scores_) throw std::logic_error("ernie pair: verify scores were not enabled");
        final_.clear();
        send_window(WindowCommand{WindowOp::verify, static_cast<std::uint32_t>(ids.size()), read_scores ? 1U : 0U});
        // The window in ONE forward of k rows (shared verify window): the rank's rows are batch invariant (bits of every
        // row = the serial one-row step, decode-timing identity of fd5cd0e0f9); one contiguous seam send.
        const auto rows = static_cast<unsigned>(ids.size());
        const auto seam = device_.lead_rows(ids, StepInfo{request_.chat, position_, rows, exec::Phase::verify});
        if (seam.size() != std::size_t{rows} * kFlatFloats) throw std::logic_error("ernie pair: wrong verify seam size");
        link_.send(std::as_bytes(seam));
    }
    void receive_window(std::span<std::uint32_t> top) {
        link_.receive(std::as_writable_bytes(top));
        if (scores_) receive_scores(link_, final_);
    }

public:
    // Sampled lanes (LeadRequest::final_logits / sample): the scores of the last window's last row (or the prompt's).
    [[nodiscard]] bool final_logits_supported() const { return scores_; }
    [[nodiscard]] std::uint32_t logit_width() const { return vocab_; }
    void read_slot_logits(std::uint32_t row, std::span<float> out) const {
        if (!opened_ || !scores_ || row != 0U || out.empty() || out.size() != vocab_ || out.size() != final_.size())
            throw std::logic_error("ernie pair: final logits row");
        std::copy(final_.begin(), final_.end(), out.begin());
    }
    void read_slot_window_logits(std::uint32_t, std::uint32_t row, std::span<float> out) const {
        const auto vocab = logit_width();
        if (!opened_ || !scores_ || !vocab || out.size() != vocab || row >= final_.size() / vocab)
            throw std::logic_error("ernie pair: missing verify logits row");
        std::ranges::copy(std::span(final_).subspan(std::size_t(row) * vocab, vocab), out.begin());
    }
    // The lead's selector left the model arm: the follower stops feeding the drafter for this request (once).
    void set_live(bool live) {
        if (!opened_ || live || !live_) return;
        send_window(WindowCommand{WindowOp::live, 0U});
        live_ = false;
    }
    void commit_slot_window(std::uint32_t, std::span<const std::uint32_t> ids, std::uint32_t keep) {
        if (keep < ids.size()) {
            final_.clear();
            device_.rewind(position_ + keep);
        }
        send_window(WindowCommand{WindowOp::commit, keep});
        position_ += keep;
    }
    void decode_slots(std::span<const std::uint32_t>, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        issue_decode(ids);
        finish_decode(ids, top);
    }
    void release_slot(std::uint32_t) {
        if (!opened_) return;
        send_window(WindowCommand{WindowOp::end, 0U});
        opened_ = started_ = false;
        final_.clear();
    }
    void abort() {
        if constexpr (requires { link_.abort(std::string{}); }) {
            if (started_) link_.abort("ernie pair verify stopped");
        }
    }
    void propose(std::uint32_t anchor, std::uint32_t depth, std::vector<std::uint32_t>& out) {
        constexpr auto width = static_cast<std::size_t>(draft_data::dims::hidden);
        std::vector<float> embedding(width * (send_noise_ ? 2U : 1U));
        device_.read_embedding(anchor, std::span(embedding).first(width));
        if (send_noise_) {
            device_.read_embedding(dspark_declaration.noise_token, std::span(embedding).last(width));
            send_noise_ = false;
        }
        send_window(WindowCommand{WindowOp::propose, depth, anchor});
        link_.send(std::as_bytes(std::span(embedding)));
        out.resize(depth);
        link_.receive(std::as_writable_bytes(std::span(out)));
    }
    // This lane's part of a propose_round (lead_propose_round): the rows propose() sends, appended to `embeddings`.
    [[nodiscard]] ProposeLane stage_proposal(std::uint32_t anchor, std::uint32_t depth, std::vector<float>& embeddings) {
        if (!cohort_lane_) throw std::logic_error("ernie pair: a draft round needs cohort lanes");
        constexpr auto width = static_cast<std::size_t>(draft_data::dims::hidden);
        const bool noise = send_noise_;
        const auto at = embeddings.size();
        embeddings.resize(at + width * (noise ? 2U : 1U));
        device_.read_embedding(anchor, std::span(embeddings).subspan(at, width));
        if (noise) device_.read_embedding(dspark_declaration.noise_token, std::span(embeddings).subspan(at + width, width));
        send_noise_ = false;
        return {*cohort_lane_, depth, anchor, noise ? 1U : 0U};
    }

private:
    void send_window(const WindowCommand& command) {
        if (cohort_lane_) send_value(link_, CohortCommand{CohortOp::window, *cohort_lane_});
        send_value(link_, command);
    }
    Device& device_;
    Link& link_;
    const LeadRequest& request_;
    bool model_requested_, model_ready_ = false;
    bool send_noise_ = true, started_ = false, opened_ = false, live_ = false;
    bool scores_ = static_cast<bool>(request_.sample) || request_.final_logits || token_sampling_enabled(request_.sampling);
    std::optional<std::uint32_t> cohort_lane_;
    std::vector<float> final_;
    std::uint32_t position_ = 0, end_ = 0, vocab_ = 0;
};

// Lead half of the packed decode command. Each slot owns its score row and
// frontier, as with a solo verify. The caller aborts the pair on a wire error.
// Issue half: stage 0 of the packed round and its sends (command, members, seam).
template <class Device, class Link, class SlotFor>
void issue_group_decode(Device& device, Link& link, ::strix::pair::layers::CohortLayers& payload,
                        ::strix::pair::layers::LayerDecodeRound& round,
                        std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> ids, SlotFor&& slot_for) {
    if (lanes.size() != ids.size()) throw std::invalid_argument("ernie pair: decode round token extent");
    const auto plan = round.plan(lanes, [&](std::uint32_t lane) { return slot_for(lane).decode_frontier(); });
    const auto hidden = device.lead_group(plan, ids);
    if (hidden.size() != lanes.size() * kFlatFloats)
        throw std::logic_error("ernie pair: wrong decode round seam size");
    send_value(link, CohortCommand{CohortOp::decode_round, static_cast<std::uint32_t>(lanes.size())});
    link.send(std::as_bytes(lanes));
    payload.send(std::as_bytes(hidden));
}

// Finish half: the last stage's ids (and each scored lane's frame), then every member's frontier advances.
template <class SlotFor>
void finish_group_decode_round(::strix::pair::layers::CohortLayers& payload, std::span<const std::uint32_t> lanes,
                               std::span<std::uint32_t> top, SlotFor&& slot_for) {
    if (lanes.size() != top.size()) throw std::invalid_argument("ernie pair: decode round token extent");
    payload.receive(std::as_writable_bytes(top));
    for (const auto lane : lanes) slot_for(lane).finish_group_decode();
}

template <class Device, class Link, class SlotFor>
void lead_group_decode(Device& device, Link& link, ::strix::pair::layers::CohortLayers& payload,
                       ::strix::pair::layers::LayerDecodeRound& round,
                       std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> ids,
                       std::span<std::uint32_t> top, SlotFor&& slot_for) {
    if (lanes.size() != ids.size() || ids.size() != top.size())
        throw std::invalid_argument("ernie pair: decode round token extent");
    issue_group_decode(device, link, payload, round, lanes, ids, slot_for);
    finish_group_decode_round(payload, lanes, top, slot_for);
}

// --pair-decode-shape (rank 0, with --pair-decode-batch on). grouped: one packed round of every ready row (the control
// and the default). rotated: the rows of each step go out as two cohorts whenever the step is admitted. auto: the shared
// choose_decode_shape picks from this lead's own stage timings, and the shared meter demotes rotation when its measured
// rounds do not beat grouped. The follower is unchanged: it serves the cohorts' commands in arrival order.
enum class DecodeShapeMode : std::uint8_t { grouped, rotated, automatic };

[[nodiscard]] inline std::optional<DecodeShapeMode> parse_decode_shape(std::string_view word) {
    if (word == "grouped") return DecodeShapeMode::grouped;
    if (word == "rotated") return DecodeShapeMode::rotated;
    if (word == "auto") return DecodeShapeMode::automatic;
    return std::nullopt;
}
[[nodiscard]] inline const char* decode_shape_mode_name(DecodeShapeMode mode) noexcept {
    switch (mode) {
    case DecodeShapeMode::grouped: return "grouped";
    case DecodeShapeMode::rotated: return "rotated";
    case DecodeShapeMode::automatic: return "auto";
    }
    return "?";
}

// What one step ran (decode work for the shared receipts) and, when rotation was asked for but not run, why.
struct DecodeShapeStep {
    ::strix::pair::DecodeShape shape = ::strix::pair::DecodeShape::grouped;
    std::uint32_t passes = 1U, max_pass_rows = 0U;
    const char* kept_grouped = nullptr;
};

// The ERNIE binder of the shared cohort rotation (strix/pair/lane_overlap.hpp). The shared scheduler hands it one step
// at a time, so the two cohorts rotate inside the step: issue A, issue B, finish A, finish B (rotate_decode_cohorts with
// one round per cohort, drained_steps pricing). A cohort of two or more rows is a packed decode round; a one-row cohort
// is that lane's own decode (issue_decode / finish_decode).
// Admission of a step (otherwise the step is one packed round):
//   - a one-way payload (CohortLayers::one_way: the transport verifies delivery); an acknowledged bulk send would read
//     the first cohort's reply as its acknowledgement;
//   - rows_invariant: the binder's contract that a row's ids depend neither on the other rows nor on the row count
//     (the rank's batch-invariant decode); without it neither cohort may leave the packed round;
//   - two non-empty cohorts;
//   - the first cohort's reply stays unread while the second's seam is sent, so it must be ids only
//     (decode_reply_small) and, for a one-row cohort, overlappable (its commit is sent after the second cohort).
//     The second cohort is finished last, so it may read scores or feed the drafter.
// Timings (auto and rotated): stage 0 = the lead's issue time per cohort (stage-0 forward + sends); last = the wait for
// a reply of a pass that ran alone (packed rounds only). Exactness: each row keeps its own state and frontier; with the
// rows_invariant contract the ids equal the packed round's. Failure: a throw leaves up to two rounds on the wire, the
// caller aborts the pair (as for every wire error).
class PairDecodeShapes {
public:
    using Clock = std::function<double()>;  // milliseconds, monotonic

    PairDecodeShapes(DecodeShapeMode mode, bool rows_invariant, Clock now = {}, std::size_t window = 64U,
                     std::size_t min_samples = 8U)
        : mode_(mode), rows_invariant_(rows_invariant), now_(now ? std::move(now) : Clock(steady_ms)),
          meter_(window, min_samples) {}

    [[nodiscard]] DecodeShapeMode mode() const { return mode_; }
    [[nodiscard]] ::strix::pair::DecodeShapeMeter& meter() { return meter_; }
    [[nodiscard]] const ::strix::pair::DecodeShapeMeter& meter() const { return meter_; }
    [[nodiscard]] std::uint64_t kept_grouped(std::string_view reason) const {
        const auto it = kept_.find(std::string(reason));
        return it == kept_.end() ? 0U : it->second;
    }

    // select(lane): the lead device's slot selection before a one-row cohort's own decode.
    template <class Device, class Link, class SlotFor, class Select>
    DecodeShapeStep decode(Device& device, Link& link, ::strix::pair::layers::CohortLayers& payload,
                           ::strix::pair::layers::LayerDecodeRound& round, std::span<const std::uint32_t> lanes,
                           std::span<const std::uint32_t> ids, std::span<std::uint32_t> top, SlotFor&& slot_for,
                           Select&& select) {
        namespace sp = ::strix::pair;
        if (lanes.size() != ids.size() || ids.size() != top.size())
            throw std::invalid_argument("ernie pair: decode round token extent");
        const auto rows = static_cast<std::uint32_t>(lanes.size());
        if (mode_ == DecodeShapeMode::grouped) {  // the incumbent packed round, untimed
            lead_group_decode(device, link, payload, round, lanes, ids, top, slot_for);
            return {sp::DecodeShape::grouped, 1U, rows, nullptr};
        }
        if (rows < 2U) throw std::logic_error("ernie pair: a packed decode round needs two rows");
        for (std::size_t i = 0; i < lanes.size(); ++i)
            for (std::size_t j = 0; j < i; ++j)
                if (lanes[i] == lanes[j]) throw std::invalid_argument("ernie pair: duplicate decode round lane");
        rows_.clear();
        double state = 0.0;
        for (std::uint32_t i = 0; i < rows; ++i) {
            const double context = static_cast<double>(slot_for(lanes[i]).decode_frontier());
            rows_.push_back({i, context});
            state += context;
        }
        sp::DecodeShapeInputs in;
        in.rows = rows_;
        in.rows_invariant = rows_invariant_;
        in.lanes_allowed = false;  // the per-lane form is the --pair-decode-batch off route
        in.drained_steps = true;
        auto cohorts = sp::split_decode_cohorts(rows_);
        const char* refusal = payload.one_way() ? admit(cohorts, lanes, slot_for) : "acked-payload";
        const auto choice = meter_.choose(in);  // nullopt until both stages have their samples
        const double grouped_ms = choice ? choice->grouped_ms : 0.0;
        const double rotated_ms = choice && std::isfinite(choice->rotated_ms) ? choice->rotated_ms : 0.0;
        if (!refusal && mode_ == DecodeShapeMode::automatic) {
            if (!choice) refusal = "unmeasured";
            else if (meter_.demoted(sp::DecodeShape::rotated)) refusal = "demoted";
            else if (choice->shape != sp::DecodeShape::rotated) refusal = "predicted-grouped";
        }
        if (refusal) {
            ++kept_[refusal];
            const double t0 = now_();
            issue_group_decode(device, link, payload, round, lanes, ids, slot_for);
            const double t1 = now_();
            finish_group_decode_round(payload, lanes, top, slot_for);
            const double t2 = now_();
            meter_.first.add(rows, state, t1 - t0);
            meter_.last.add(rows, state, t2 - t1);
            meter_.record(sp::DecodeShape::grouped, grouped_ms, grouped_ms, t2 - t0);
            return {sp::DecodeShape::grouped, 1U, rows, refusal};
        }
        std::array<std::vector<std::uint32_t>, 2> c_lanes, c_ids, c_top;
        std::array<double, 2> c_state{};
        for (std::size_t c = 0; c < 2U; ++c)
            for (const auto row : cohorts[c]) {
                c_lanes[c].push_back(lanes[row]);
                c_ids[c].push_back(ids[row]);
                c_top[c].push_back(0U);
                c_state[c] += rows_[row].state_cost;
            }
        std::array<bool, 2> issued{};
        const double t0 = now_();
        const auto stats = sp::rotate_decode_cohorts(
            [&](std::size_t c) {
                if (issued[c]) return false;  // one round per cohort: the step drains
                issued[c] = true;
                const double start = now_();
                if (c_lanes[c].size() == 1U) {
                    select(c_lanes[c][0]);
                    slot_for(c_lanes[c][0]).issue_decode(c_ids[c]);
                } else {
                    issue_group_decode(device, link, payload, round, c_lanes[c], c_ids[c], slot_for);
                }
                meter_.first.add(c_lanes[c].size(), c_state[c], now_() - start);
                return true;
            },
            [&](std::size_t c) {
                if (c_lanes[c].size() == 1U) {
                    select(c_lanes[c][0]);
                    slot_for(c_lanes[c][0]).finish_decode(c_ids[c], c_top[c]);
                } else {
                    finish_group_decode_round(payload, c_lanes[c], c_top[c], slot_for);
                }
            });
        meter_.record(sp::DecodeShape::rotated, rotated_ms, grouped_ms, now_() - t0);
        if (stats.finished != 2U) throw std::logic_error("ernie pair: a decode cohort did not finish");
        for (std::size_t c = 0; c < 2U; ++c)
            for (std::size_t k = 0; k < cohorts[c].size(); ++k) top[cohorts[c][k]] = c_top[c][k];
        return {sp::DecodeShape::rotated, 2U,
                static_cast<std::uint32_t>(std::max(cohorts[0].size(), cohorts[1].size())), nullptr};
    }

    // One receipt line: mode, contract, rounds per shape with mean predicted and measured ms, regret, refusals.
    [[nodiscard]] std::string describe() const {
        namespace sp = ::strix::pair;
        std::string out = std::string("ernie pair decode shape mode=") + decode_shape_mode_name(mode_) +
                          " rows_invariant=" + (rows_invariant_ ? "1" : "0");
        for (const auto shape : {sp::DecodeShape::grouped, sp::DecodeShape::rotated}) {
            const auto& r = meter_.total(shape);
            const double n = r.rounds == 0U ? 1.0 : static_cast<double>(r.rounds);
            out += std::string(" ") + sp::decode_shape_name(shape) + "{rounds=" + std::to_string(r.rounds) +
                   " predicted_ms=" + std::to_string(r.predicted_ms / n) + " measured_ms=" +
                   std::to_string(r.measured_ms / n) + "}";
        }
        out += " rotated_regret_ms=" + std::to_string(meter_.regret_ms(sp::DecodeShape::rotated));
        for (const auto& [reason, count] : kept_) out += " kept_grouped." + reason + "=" + std::to_string(count);
        return out;
    }

private:
    static double steady_ms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    // Orders the cohorts so the first one may stay unread; nullptr when the step may rotate.
    template <class SlotFor>
    const char* admit(::strix::pair::DecodeCohorts& cohorts, std::span<const std::uint32_t> lanes,
                      SlotFor&& slot_for) const {
        if (!rows_invariant_) return "rows-not-invariant";
        if (cohorts[0].empty() || cohorts[1].empty()) return "one-cohort";
        const auto may_lead = [&](const std::vector<std::uint32_t>& cohort) {
            for (const auto row : cohort) {
                auto& slot = slot_for(lanes[row]);
                if (!slot.decode_reply_small()) return false;
                if (cohort.size() == 1U && !slot.decode_overlappable()) return false;
            }
            return true;
        };
        const bool first = may_lead(cohorts[0]), second = may_lead(cohorts[1]);
        if (!first && !second) return "scored-reply";
        // Prefer a packed round first: the lone lane's own decode then runs last, with nothing issued after it.
        if (!first || (second && cohorts[0].size() == 1U && cohorts[1].size() > 1U)) std::swap(cohorts[0], cohorts[1]);
        return nullptr;
    }

    DecodeShapeMode mode_;
    bool rows_invariant_;
    Clock now_;
    ::strix::pair::DecodeShapeMeter meter_;
    std::vector<::strix::pair::DecodeRow> rows_;
    std::map<std::string, std::uint64_t> kept_;
};

// One grouped target pass, with a separate prefix commit for each slot.
template <class Device, class Link, class SlotFor>
void lead_group_verify(Device& device, Link& link, ::strix::pair::layers::CohortLayers& payload,
                       session::SlotBook& windows, std::span<const session::SlotRows> groups,
                       std::span<const std::uint32_t> ids, std::span<std::uint32_t> top, SlotFor&& slot_for) {
    if (!windows.pending().empty()) throw std::logic_error("ernie pair: unresolved grouped verify");
    for (const auto& group : groups)
        windows.set_committed(group.slot, slot_for(group.slot).decode_frontier(group.rows));
    const auto& plan = windows.plan(groups);
    const auto rows = windows.planned_rows();
    if (rows != ids.size() || rows != top.size())
        throw std::invalid_argument("ernie pair: grouped verify token extent");
    const auto hidden = device.lead_group(plan, ids);
    if (hidden.size() != std::size_t{rows} * kFlatFloats)
        throw std::logic_error("ernie pair: grouped verify seam size");
    send_value(link, CohortCommand{CohortOp::verify_round, static_cast<std::uint32_t>(groups.size())});
    link.send(std::as_bytes(groups));
    payload.send(std::as_bytes(hidden));
    payload.receive(std::as_writable_bytes(top));
    for (const auto& group : groups) slot_for(group.slot).receive_group_scores();
    windows.finish(false);
}

template <class Device, class Link, class SlotFor>
void lead_group_commit(Device& device, Link& link, session::SlotBook& windows,
                       std::span<const std::uint32_t> keep, SlotFor&& slot_for) {
    windows.check_accept(keep);
    send_value(link, CohortCommand{CohortOp::commit_round, static_cast<std::uint32_t>(keep.size())});
    link.send(std::as_bytes(keep));
    for (std::size_t i = 0; i < keep.size(); ++i) {
        const auto& group = windows.pending()[i];
        device.select_slot(group.slot);
        slot_for(group.slot).commit_group_window(group.rows, keep[i]);
    }
    windows.commit(keep);
}

// draft_lanes on the layer pair: the lanes of one round in ONE propose_round message (the lanes, then their embedding
// rows in lane order, then the reply of every lane's ids in lane order). Each lane's part is PairSlot::stage_proposal; a
// wire error leaves the link out of step, so the caller aborts the pair.
template <class Link>
void lead_propose_round(Link& link, std::span<const ProposeLane> lanes, std::span<const float> embeddings,
                        std::span<std::uint32_t> ids) {
    send_value(link, CohortCommand{CohortOp::propose_round, static_cast<std::uint32_t>(lanes.size())});
    link.send(std::as_bytes(lanes));
    link.send(std::as_bytes(embeddings));
    link.receive(std::as_writable_bytes(ids));
}

// The lead's drafter binding of the cohort. propose_round fills the round's row budget lane by lane in the rotation
// order; with a slot that drafts lanes together (lanes_draft: draft_lanes), the lanes that would draft are collected with
// the same depths and proposed in one Slot::propose_lanes call (a lone lane keeps its own chain call), and each such
// multi-lane pass counts one launch of the draft_lanes route (strix-route-counters/v1).
template <class Slot>
class PairDraft final : public serve::FixedKvLaneBinding {
public:
    PairDraft(Slot& slot, std::string_view mode, std::uint32_t model_lanes = 1U, std::uint32_t offer_rows = 0U)
        : slot_(slot), mode_(mode), offer_rows_(offer_rows), offers_(offer_rows ? model_lanes : 0U),
          lanes_counter_(draft_lanes_counter()) {
        chains_.reserve(model_lanes);
        for (std::uint32_t lane = 0; lane < model_lanes; ++lane) chains_.emplace_back(slot_, lane);
    }
    // True when the slot drafts the lanes of a round together (Slot::propose_lanes and Slot::lanes_draft()).
    [[nodiscard]] bool lanes_draft() const {
        if constexpr (requires(Slot& s, std::span<const LaneProposal> l) {
                          s.propose_lanes(l);
                          { s.lanes_draft() } -> std::convertible_to<bool>;
                      })
            return slot_.lanes_draft();
        else
            return false;
    }
    [[nodiscard]] std::uint64_t lane_rounds() const { return lane_rounds_; }

    bool ready(std::uint32_t lane) const override {
        return lane < chains_.size() && (mode_ == draft_data::drafter::policy::lookup_arm || chains_[lane].ready());
    }

    spec::ChainDrafter* chain_drafter(std::uint32_t lane, std::uint32_t anchor, std::uint64_t position) override {
        if (lane >= chains_.size() || !chains_[lane].ready()) return nullptr;
        auto& chain = chains_[lane];
        chain.bind(anchor, position);
        return &chain;
    }

    std::vector<spec::ChainArm> chain_arms(std::uint32_t lane, std::uint32_t anchor, std::uint64_t position) override {
        if (mode_ != "auto" || !ready(lane)) return {};
        std::vector<spec::ChainArm> arms;  // the model's preference order (speculation.arms): arm 0 starts
        for (const auto name : draft_data::drafter::arms) {
            if (name == draft_data::drafter::policy::lookup_arm)  // the cheap base: fast exits return to it
                arms.push_back({.name = std::string(name),
                                .probe_max_tokens = draft_data::drafter::policy::lookup_probe_max_tokens, .base = true});
            else if (name == dspark_declaration.id)
                arms.push_back({.chain = chain_drafter(lane, anchor, position), .name = std::string(name),
                                .available = [](std::uint64_t at, std::uint32_t rows) { return rows > 1U && fits(at); },
                                .copy = false,
                                // the shared selector retires DSpark for the request (repeated fast exits, or past its
                                // ring positions): the follower stops feeding the drafter (taps observer detached)
                                .retired = [this, lane] { chains_[lane].retire(); },
                                .expired = [](std::uint64_t at) { return !fits(at); }});
        }
        return arms;
    }
    [[nodiscard]] bool round_drafts() const override {
        return offer_rows_ != 0U && (mode_ == "auto" || mode_ == dspark_declaration.id);
    }
    void propose_round(std::span<const serve::CohortProposal> lanes) override {
        for (auto& offer : offers_) offer.clear();
        if (lanes.empty()) return;
        // A DSpark launch and its pair exchange cost one full block even for
        // a single proposal. Fill one prefix before opening another and age
        // the starting lane so the physical extra rows rotate across requests.
        std::uint32_t remaining = offer_rows_;
        auto next = offer_cursor_ % lanes.size();
        const bool together = lanes_draft();
        batch_.clear();
        for (std::size_t visited = 0; remaining != 0U && visited < lanes.size(); ++visited) {
            const auto& lane = lanes[next];
            next = (next + 1U) % lanes.size();
            if (lane.output != serve::CohortOutput::greedy || lane.room == 0U) continue;
            if (auto* chain = chain_drafter(lane.lane, lane.pending, lane.position)) {
                auto& offer = offers_.at(lane.lane);
                const auto depth = std::min(lane.room, remaining);
                if (!together) {
                    chain->draft({}, depth, offer);
                    remaining -= static_cast<std::uint32_t>(offer.size());
                } else if (fits(lane.position)) {  // the chain's own guard: past the ring positions it drafts nothing
                    batch_.push_back({lane.lane, lane.pending, depth, &offer});
                    remaining -= depth;  // the chain fills its whole depth
                }
            }
        }
        offer_cursor_ = next;
        if (batch_.size() == 1U) {  // a lone drafting lane keeps its own chain call (the one-lane pass)
            chains_[batch_.front().lane].draft({}, batch_.front().depth, *batch_.front().out);
        } else if (batch_.size() > 1U) {
            if constexpr (requires { slot_.propose_lanes(std::span<const LaneProposal>(batch_)); })
                slot_.propose_lanes(std::span<const LaneProposal>(batch_));
            ++lane_rounds_;
            auto counter = lanes_counter_;  // one launch of the draft_lanes route per multi-lane pass (no capture)
            counter.launched();
        }
    }
    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& ids,
                 std::vector<double>& probabilities) override {
        const auto& offer = offers_.at(lane);
        ids.assign(offer.begin(), offer.begin() + static_cast<std::ptrdiff_t>(std::min<std::size_t>(room, offer.size())));
        probabilities.clear();
    }
    void tune(spec::BlockConfig& config) const override {
        if (std::ranges::none_of(chains_, &Chain::ready)) return;
        config = spec::parallel_block_config(dspark_block_policy, draft_data::drafter::policy::pass_prior_ms, config);
        config.copy = mode_ != dspark_declaration.id;
        config.hybrid = false;
    }
    void seed(spec::BlockDrafter& drafter) const override {
        drafter.seed_verify_curve(std::span(draft_data::drafter::policy::verify_prior_ms), kVerifyRows);
    }

private:
    static bool fits(std::uint64_t position) {
        return position <= model::narrow<std::uint64_t>(draft_data::drafter::policy::context_positions) -
                           dspark_declaration.block;
    }
    // The route counter of the multi-lane passes: installed on the draft_lanes route outside any counting scope (no
    // capture is recorded); each pass launches a copy, so the serving receipt (strix-route-counters/v1) counts one
    // launch per multi-lane pass and no replay.
    static exec::GraphRouteCounter draft_lanes_counter() {
        const exec::RouteCounterScope detached(nullptr);
        const exec::GraphRouteScope route(exec::GraphRoute::draft_lanes);
        const exec::GraphRecording recording;
        exec::GraphRouteCounter counter;
        counter.installed(recording);
        return counter;
    }

    class Chain final : public spec::ChainDrafter {
    public:
        Chain(Slot& slot, std::uint32_t lane) : slot_(slot), lane_(lane) {}
        [[nodiscard]] bool ready() const {
            if constexpr (requires { slot_.model_ready(lane_); }) return slot_.model_ready(lane_);
            else return slot_.model_ready();
        }
        void bind(std::uint32_t anchor, std::uint64_t position) {
            anchor_ = anchor;
            position_ = position;
        }
        void retire() {
            if constexpr (requires { slot_.set_live(lane_, false); }) slot_.set_live(lane_, false);
            else if constexpr (requires { slot_.set_live(false); }) slot_.set_live(false);
        }
        void draft(std::span<const std::uint32_t>, std::uint32_t depth, std::vector<std::uint32_t>& out) override {
            out.clear();
            if (!fits(position_) || !ready()) return;
            if constexpr (requires { slot_.propose(lane_, anchor_, depth, out); })
                slot_.propose(lane_, anchor_, depth, out);
            else
                slot_.propose(anchor_, depth, out);
        }
        void accept(std::span<const std::uint32_t> emitted) override {
            if (!emitted.empty()) anchor_ = emitted.back();
            position_ += emitted.size();
        }

    private:
        Slot& slot_;
        std::uint32_t lane_;
        std::uint32_t anchor_ = 0;
        std::uint64_t position_ = 0;
    };

    Slot& slot_;
    std::string_view mode_;
    std::vector<Chain> chains_;
    std::uint32_t offer_rows_;
    std::size_t offer_cursor_ = 0U;
    std::vector<std::vector<std::uint32_t>> offers_;
    std::vector<LaneProposal> batch_;
    exec::GraphRouteCounter lanes_counter_;
    std::uint64_t lane_rounds_ = 0U;
};

// The one scheduling resolver of the pair cohort: the command line (generate) and the server (src/ernie/serve) read it.
// The whole prompt is one layer-pipeline call (prompt_slice = context); drafts come from the lone-lane speculator only.
[[nodiscard]] inline serve::CohortConfig cohort_config(std::uint32_t context, std::string_view mode,
                                                        std::uint32_t depth = kVerifyRows - 1U,
                                                        std::uint32_t slots = 1U, bool drafted_rounds = false) {
    serve::CohortConfig config;
    config.prompt_slice = context;
    config.context_draft = false;
    config.sampled_drafts = mode != "off" && depth != 0U;
    config.lane_speculation = {.enabled = mode != "off" && depth != 0U, .max_rows = depth + 1U, .log = true};
    if (drafted_rounds) {
        config.context_draft = mode == "auto" || mode == draft_data::drafter::policy::lookup_arm;
        config.max_draft = depth;
        config.lane_speculation.max_live = slots;
        config.lane_speculation.batch_verify = true;
        config.price_mixed_rows = true;
    }
    return config;
}

template <class Device, class Link>
LeadResult generate(Device& device, Link& link, const LeadRequest& request,
                    std::string_view mode = draft_data::drafter::policy::default_arm, std::uint32_t depth = kVerifyRows - 1U) {
    const auto context = std::min(request.context, kContextMax);
    if (mode == "off" || depth == 0U || request.sample || request.prompt.empty() ||
        request.prompt.size() >= context || request.max_tokens <= 1U) {
        if (!token_sampling_enabled(request.sampling)) return lead_generate(device, link, request);
        TokenSampler sampler(request.sampling, {});
        auto sampled = request;
        sampled.sample = [&](std::span<const float> logits, std::uint64_t position) {
            return sampler.decide(logits, position, nullptr).token;
        };
        return lead_generate(device, link, sampled);
    }
    check_window(request.window);
    const bool model = mode == "auto" || mode == dspark_declaration.id;
    // The session uses the same context ceiling in the wire header and the cohort.
    auto bounded = request;
    bounded.context = context;
    auto slot = std::make_unique<PairSlot<Device, Link>>(device, link, bounded, model);
    auto* const resident = slot.get();
    serve::FixedKvCohort<PairSlot<Device, Link>> backend(std::move(slot), context, kVerifyRows, 1U);
    backend.bind_lanes(std::make_unique<PairDraft<PairSlot<Device, Link>>>(*resident, mode));
    serve::CohortDecoder decoder(backend, cohort_config(context, mode, depth));
    serve::CohortRequest run;
    run.prompt.assign(request.prompt.begin(), request.prompt.end());
    run.max_tokens = request.max_tokens;
    run.context_tokens = context - static_cast<std::uint32_t>(request.prompt.size());
    run.stop.assign(request.stops.begin(), request.stops.end());
    run.sampling = request.sampling;
    run.sampler_options.acceptance = SampledAcceptance::coupled;
    run.publish = request.publish;
    run.reuse = run.retain = false;
    decoder.submit(std::move(run));
    try {
        decoder.run();
    } catch (...) {
        resident->abort();
        throw;
    }
    auto results = decoder.take_finished();
    const auto& result = results.at(0);
    if (!result.error.empty()) {
        resident->abort();
        throw std::runtime_error(result.error);
    }
    return {static_cast<std::uint32_t>(result.ids.size()), result.first_ms - result.submit_ms,
            result.done_ms - result.submit_ms, std::string(result.finish), result.steps + 1U, result.lane_speculation};
}

}  // namespace strix::ernie::pair
