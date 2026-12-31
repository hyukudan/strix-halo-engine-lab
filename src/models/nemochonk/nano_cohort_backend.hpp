#pragma once
// Plain-decode multi-slot CohortBackend adapter for NemoChonk-Nano-95B (GGUF).
//
// Adapts strix::nemochonk::gguf_nano::NanoRunner's single-state prefill and
// multi-slot (T = C, 1 token per slot) decode kernels to the shared
// strix::serve::CohortBackend contract without adding any device kernels or
// custom schedulers.
//
// Scope:
//  - Plain decode (1 row per lane per forward) plus optional multi-slot K=1
//    speculative verify (2 rows per lane when MTP is enabled and live lanes
//    are within the drafting cap; no SlotDraftGate, no burst_one_pass).
//  - Greedy device-argmax path only (supports_final_logits() == false).
//  - Active-lane dispatch:
//      * 1 active lane  -> copy slot -> single state, forward_batch_device(1)
//                          (reuses decode_graph), argmax_single_device, copy back.
//      * 2+ active lanes -> forward_multislot_device(width = max_lane + 1)
//                          (graphs full width and stable small HIP batches),
//                          argmax_batch_device(width). Free gap slots < width
//                          receive dummy (tok=0, pos=0) and are reset on their
//                          next prefill(..., first=true). If any inactive gap
//                          slot < max_lane holds live state (pos > 0, e.g. a
//                          restored slot), verify falls back to verify_single
//                          per active lane so the gap slot is never clobbered.

#include "gguf_nano_adapter.cuh"
#include "nano_cohort_prefill.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/session/kv.hpp"

#include "strix/env_flags.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef __HIPCC__
#define STRIX_NANO_COHORT_API(name) hip##name
#else
#define STRIX_NANO_COHORT_API(name) cuda##name
#endif

namespace strix::nemochonk::nano_serve {

namespace gn = strix::nemochonk::gguf_nano;
namespace gpu = strix::exec::gpu_rows;
namespace sv = strix::serve;

class NanoCohortBackend final : public sv::CohortBackend {
public:
    static constexpr std::uint32_t kMinSlots = 2U;
    static constexpr std::uint32_t kMaxSlots = 64U;

    NanoCohortBackend(gn::NanoRunner& runner, std::uint32_t slots, std::uint32_t max_positions,
                      bool mtp_h_first = false, bool mtp_pre_norm = false)
        : runner_(runner),
          slots_(slots),
          max_positions_(max_positions),
          mtp_(runner_.d_slot_accept != nullptr && runner_.mtp_drafter != nullptr &&
               runner_.mtp_prev_h_slots != nullptr && runner_.d_slot_tok_ids != nullptr &&
               runner_.d_slot_draft_ids != nullptr && runner_.d_mtp_pos_slots != nullptr &&
               runner_.mtp_emb_slots != nullptr && runner_.mtp_h_out_slots != nullptr &&
               runner_.mtp_drafter->attn_cache_slots != nullptr),
          mtp_h_first_(mtp_h_first),
          mtp_pre_norm_(mtp_pre_norm),
          pos_(slots, 0U),
          prefill_top_(slots, 0U),
          has_prefill_top_(slots, false),
          slot_tok_(slots, 0U),
          slot_pos_(slots, 0U),
          slot_active_(slots, 0U),
          draft_(slots, 0U),
          accept_(slots, 0U),
          warm_mask_(slots, 0U),
          warmed_(slots, 0U),
          proposed_(slots, 0U) {
        static_assert(sizeof(unsigned) == sizeof(std::uint32_t), "NanoRunner expects 32-bit token ids");
        if (slots_ < kMinSlots || slots_ > kMaxSlots) {
            throw std::invalid_argument("NanoCohortBackend: --slots must be in 2..64");
        }
        if (max_positions_ == 0U) {
            throw std::invalid_argument("NanoCohortBackend: max_positions must be positive");
        }
        if (runner_.gdp_mem_slots.empty() || runner_.attn_cache_slots.empty() || !runner_.d_pos_slots) {
            throw std::logic_error("NanoCohortBackend: runner.init_multislot(slots, false) must run first");
        }
        void* host = nullptr;
        const auto bytes = std::max<std::size_t>(runner_.d_batch_best_id.n, 2U * slots_) * sizeof(unsigned);
#ifdef __HIPCC__
        gpu::check(hipHostMalloc(&host, bytes, 0));
#else
        gpu::check(cudaMallocHost(&host, bytes));
#endif
        readback_.reset(static_cast<unsigned*>(host));
    }

    [[nodiscard]] std::uint32_t lanes() const override { return slots_; }
    [[nodiscard]] std::uint32_t rows_per_forward() const override { return mtp_ ? (2U * slots_) : slots_; }
    [[nodiscard]] std::uint32_t max_batch_verify_rows() const override { return mtp_ ? (2U * slots_) : slots_; }
    [[nodiscard]] std::uint32_t max_positions() const override { return max_positions_; }
    [[nodiscard]] bool supports_final_logits() const override { return false; }
    [[nodiscard]] bool prefill_emits_first() const override { return true; }
    [[nodiscard]] bool device_drafts() const override { return mtp_; }
    [[nodiscard]] bool proposes_in_round() const override { return mtp_; }
    [[nodiscard]] bool propose_round_requires_all_active() const override { return mtp_; }

    [[nodiscard]] std::uint32_t decode_round_rows(std::span<const std::uint32_t> active,
                                                  std::uint32_t offered) const override {
        if (!mtp_) return offered;
        const std::uint32_t n = static_cast<std::uint32_t>(active.size());
        if (!verify2_eligible_lanes(active)) return std::min(offered, n);
        return std::min(offered, 2U * n);
    }

    void propose_round(std::span<const sv::CohortProposal> lanes) override {
        if (!mtp_ || lanes.empty()) return;
        std::fill(proposed_.begin(), proposed_.end(), 0U);
        std::fill(warmed_.begin(), warmed_.end(), 0U);
        std::uint32_t max_lane = 0U;
        for (const auto& p : lanes) {
            check_lane(p.lane);
            if (p.lane > max_lane) max_lane = p.lane;
            if (pos_[p.lane] == 0U || pos_[p.lane] + 2U > max_positions_) return;
        }
        const unsigned width = max_lane + 1U;
        std::fill_n(slot_active_.begin(), width, 0U);
        std::fill_n(slot_tok_.begin(), width, 0U);
        std::fill_n(slot_pos_.begin(), width, 1U);
        for (const auto& p : lanes) {
            slot_active_[p.lane] = 1U;
            slot_tok_[p.lane] = p.pending;
            slot_pos_[p.lane] = pos_[p.lane];
        }
        for (unsigned s = 0U; s < width; ++s) {
            if (!slot_active_[s] && pos_[s] != 0U) return;
        }
        try {
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                runner_.d_slot_tok_ids->p, slot_tok_.data(),
                width * sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                runner_.d_pos_slots->p, slot_pos_.data(),
                width * sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
            runner_.multislot_mtp_draft_body(width, mtp_h_first_);
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                draft_.data(), runner_.d_slot_draft_ids->p,
                width * sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyDeviceToHost), runner_.stream));
            gpu::check(STRIX_NANO_COHORT_API(StreamSynchronize)(runner_.stream));
        } catch (...) {
            (void)STRIX_NANO_COHORT_API(StreamSynchronize)(runner_.stream);
            throw;
        }
        for (const auto& p : lanes) {
            proposed_[p.lane] = 1U;
            warmed_[p.lane] = 1U;
        }
    }

    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                 std::vector<double>& probability) override {
        tokens.clear();
        probability.clear();
        if (!mtp_ || room == 0U || lane >= slots_ || !proposed_[lane]) return;
        tokens.push_back(draft_[lane]);
    }

    [[nodiscard]] sv::PrefillGroupCapacity prompt_group_capacity() const override {
        return {.members = slots_, .rows = max_positions_, .member_rows = runner_.prefill_chunk,
                .reason = "nano-single-chunk"};
    }

    void prefill_group(std::span<const sv::CohortPrompt> members) override {
        if (last_group_count_) throw std::logic_error("Nano prefill during uncommitted verify");
        const auto pack = plan_nano_group(members, pos_, max_positions_, runner_.prefill_chunk);
        if (pack.segments.empty()) {
            for (const auto& m : members) prefill_impl(m.lane, m.tokens, m.first, m.final);
            return;
        }

        // Keep the solo arithmetic and stream order. Snapshot each result before
        // reusing scratch, then fence once before publishing any lane metadata.
        try {
            std::span<const std::uint32_t> previous;
            for (const auto& s : pack.segments) {
                const auto ids = std::span(pack.tokens).subspan(s.offset, s.rows);
                // Adjacent identical cold prompts can copy the same single state.
                if (!std::ranges::equal(previous, ids)) {
                    runner_.enqueue_recurrent_reset();
                    enqueue_prefill_chunk(ids, &s.start);
                    runner_.argmax_single_device(runner_.x_buf.p, runner_.d_batch_best_id.p);
                    previous = ids;
                }
                auto* result = readback_.get() + 2U * s.lane;
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    result, runner_.d_batch_best_id.p, sizeof(unsigned),
                    STRIX_NANO_COHORT_API(MemcpyDeviceToHost), runner_.stream));
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    result + 1, runner_.bad_flag.p, sizeof(unsigned),
                    STRIX_NANO_COHORT_API(MemcpyDeviceToHost), runner_.stream));
                copy_single_state_to_slot(s.lane, s.start, s.rows);
            }
            gpu::check(STRIX_NANO_COHORT_API(StreamSynchronize)(runner_.stream));
        } catch (...) {
            (void)STRIX_NANO_COHORT_API(StreamSynchronize)(runner_.stream);
            throw;
        }
        for (const auto& s : pack.segments)
            if (readback_[2U * s.lane + 1U]) throw std::runtime_error("Nano: non-finite grouped prefill logits");
        for (const auto& s : pack.segments) {
            pos_[s.lane] = s.rows;
            prefill_top_[s.lane] = readback_[2U * s.lane];
            has_prefill_top_[s.lane] = true;
        }
    }

    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        prefill_impl(lane, tokens, first, /*compute_top=*/true);
    }

    void prefill_request(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                         const sv::CohortPrefillScope& scope) override {
        check_lane(lane);
        const std::uint64_t start = first ? 0U : static_cast<std::uint64_t>(pos_[lane]);
        const bool is_final = (scope.prompt_rows == 0U) || (start + tokens.size() >= scope.prompt_rows);
        prefill_impl(lane, tokens, first, is_final);
    }

    [[nodiscard]] std::uint32_t prefill_top(std::uint32_t lane) override {
        check_lane(lane);
        if (!has_prefill_top_[lane]) {
            throw std::logic_error("NanoCohortBackend::prefill_top called without a completed final prefill");
        }
        return prefill_top_[lane];
    }

    void verify(std::span<const sv::CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        if (groups.empty()) {
            last_group_count_ = 0U;
            return;
        }
        if (!staged_.empty()) {
            throw std::logic_error("NanoCohortBackend::verify: uncommitted verify2 round in flight");
        }
        std::size_t total_rows = 0U;
        bool any_two = false;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            check_lane(groups[i].lane);
            if (groups[i].rows == 2U) {
                if (!mtp_) {
                    throw std::invalid_argument("NanoCohortBackend::verify: 2-row verify requires MTP");
                }
                any_two = true;
            } else if (groups[i].rows != 1U) {
                throw std::invalid_argument("NanoCohortBackend::verify: rows per group must be 1 or 2");
            }
            if (pos_[groups[i].lane] >= max_positions_) {
                throw std::runtime_error("NanoCohortBackend::verify: lane position exceeds max_positions");
            }
            for (std::size_t j = 0; j < i; ++j) {
                if (groups[j].lane == groups[i].lane) {
                    throw std::invalid_argument("NanoCohortBackend::verify: duplicate lane in round");
                }
            }
            total_rows += groups[i].rows;
        }
        if (tokens.size() != total_rows || top.size() != total_rows) {
            throw std::invalid_argument("NanoCohortBackend::verify: span size mismatch");
        }

        if (any_two) {
            verify_pair_rows(groups, tokens, top);
            last_group_count_ = groups.size();
            return;
        }

        if (groups.size() == 1U) {
            verify_single(groups[0].lane, tokens[0], top[0]);
        } else {
            std::uint32_t max_lane = 0U;
            for (const auto& g : groups) {
                if (g.lane > max_lane) max_lane = g.lane;
            }
            std::fill_n(slot_active_.begin(), max_lane + 1U, 0U);
            for (const auto& g : groups) {
                slot_active_[g.lane] = 1U;
            }
            bool has_live_gap = false;
            for (unsigned s = 0U; s < max_lane; ++s) {
                if (!slot_active_[s] && pos_[s] != 0U) {
                    has_live_gap = true;
                    break;
                }
            }
            if (has_live_gap) {
                for (std::size_t i = 0; i < groups.size(); ++i) {
                    verify_single(groups[i].lane, tokens[i], top[i]);
                }
            } else {
                verify_multislot(groups, tokens, top);
            }
        }
        last_group_count_ = groups.size();
    }

    void commit(std::span<const std::uint32_t> accept) override {
        if (!staged_.empty()) {
            if (accept.size() != staged_.size()) {
                throw std::invalid_argument("NanoCohortBackend::commit: accept size does not match staged verify2");
            }
            const unsigned width = staged_width_;
            std::fill_n(accept_.begin(), width, 0U);
            bool any_reject = false;
            bool any_accept = false;
            for (std::size_t i = 0; i < staged_.size(); ++i) {
                const auto& g = staged_[i];
                const std::uint32_t kept = accept[i];
                if (kept > g.rows) {
                    throw std::invalid_argument("NanoCohortBackend::commit: keep exceeds verified row count");
                }
                const bool acc = (kept == 2U);
                accept_[g.lane] = acc ? 1U : 0U;
                if (acc) any_accept = true;
                else any_reject = true;
            }
            try {
                // Commit order (Invariant 4):
                // 1. Upload accept = (keep == 2).
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    runner_.d_slot_accept->p, accept_.data(),
                    width * sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
                // 2. Restore GDP snapshots if any lane rejected or ran 1-row.
                if (any_reject) {
                    runner_.restore_gdp_slot_snaps(width, runner_.d_slot_accept->p);
                }
                // 3. Copy prev_h rows from verify output.
                const float* hv_src = mtp_pre_norm_ ? runner_.pf.h_raw_all->p : runner_.pf.h_all->p;
#ifdef __HIPCC__
                strix::hip::core::nano_slot::mtp_copy_prev_h_slots_kernel<<<
                    dim3((runner_.cfg.hidden + 255U) / 256U, width), 256, 0, runner_.stream>>>(
                    runner_.mtp_prev_h_slots->p, hv_src, runner_.d_slot_accept->p, runner_.cfg.hidden);
#else
                gn::mtp_copy_prev_h_slots_kernel<<<
                    dim3((runner_.cfg.hidden + 255U) / 256U, width), 256, 0, runner_.stream>>>(
                    runner_.mtp_prev_h_slots->p, hv_src, runner_.d_slot_accept->p, runner_.cfg.hidden);
#endif
                // 4. Warm drafter KV for accepted lanes LAST (overwrites pf.h_all).
                //    Re-upload draft_ so copy-draft wins use the actual verified row-1 token.
                if (any_accept) {
                    gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                        runner_.d_slot_draft_ids->p, draft_.data(),
                        width * sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
                    runner_.warm_mtp_multislot(width, hv_src, mtp_h_first_);
                }
            } catch (...) {
                (void)STRIX_NANO_COHORT_API(StreamSynchronize)(runner_.stream);
                throw;
            }
            for (std::size_t i = 0; i < staged_.size(); ++i) {
                const std::uint32_t lane = staged_[i].lane;
                pos_[lane] += accept[i];
                prefill_top_[lane] = 0U;
                has_prefill_top_[lane] = false;
            }
            staged_.clear();
            staged_width_ = 0U;
            last_group_count_ = 0U;
            return;
        }
        if (accept.size() != last_group_count_) {
            throw std::invalid_argument("NanoCohortBackend::commit: accept size does not match last verify");
        }
        for (const std::uint32_t kept : accept) {
            if (kept != 1U) {
                throw std::invalid_argument("NanoCohortBackend::commit: plain decode expects keep == 1");
            }
        }
        last_group_count_ = 0U;
    }

    void discard_verify() override {
        if (!staged_.empty()) {
            for (const auto& g : staged_) {
                release(g.lane);
            }
            staged_.clear();
            staged_width_ = 0U;
        }
        last_group_count_ = 0U;
        std::fill(proposed_.begin(), proposed_.end(), 0U);
        std::fill(warmed_.begin(), warmed_.end(), 0U);
    }

    void release(std::uint32_t lane) override {
        check_lane(lane);
        pos_[lane] = 0U;
        prefill_top_[lane] = 0U;
        has_prefill_top_[lane] = false;
        draft_[lane] = 0U;
        accept_[lane] = 0U;
        warm_mask_[lane] = 0U;
        warmed_[lane] = 0U;
        proposed_[lane] = 0U;
    }

    [[nodiscard]] bool lane_state_supported() const override { return !mtp_; }
    [[nodiscard]] bool decode_rows_reusable() const override { return !mtp_; }
    [[nodiscard]] std::uint32_t lane_position(std::uint32_t lane) const {
        check_lane(lane);
        return pos_[lane];
    }

    [[nodiscard]] session::RankState capture_lane(std::uint32_t lane, std::uint64_t rows,
                                                  LaneStatePurpose /*purpose*/) override {
        check_lane(lane);
        if (last_group_count_ != 0U) {
            throw std::logic_error("NanoCohortBackend::capture_lane: uncommitted verify window in flight");
        }
        if (rows == 0U || rows > max_positions_ || rows != pos_[lane]) {
            throw std::invalid_argument("NanoCohortBackend::capture_lane: rows must equal committed lane position");
        }
        if (runner_.gdp_mem_slots.size() != runner_.gdp_hist_slots.size()) {
            throw std::logic_error("NanoCohortBackend::capture_lane: GDP mem/hist slot map mismatch");
        }

        std::shared_ptr<LaneSnapshot> snap(new LaneSnapshot(), LaneSnapshotDeleter{});
        snap->rows = rows;
        snap->max_positions = max_positions_;
        snap->prefill_top = has_prefill_top_[lane] ? prefill_top_[lane] : 0U;
        snap->has_prefill_top = has_prefill_top_[lane];
        snap->gdp.reserve(runner_.gdp_mem_slots.size());
        snap->attn.reserve(runner_.attn_cache_slots.size());

        // Pre-validate every buffer and pre-allocate all host slices before queuing any async D2H
        // copies so validation or allocation failures never unwind with DMA still writing into host memory.
        std::uint64_t payload_bytes = 0U;
        for (const auto& [l, ms_ptr] : runner_.gdp_mem_slots) {
            const auto hist_it = runner_.gdp_hist_slots.find(l);
            if (!ms_ptr || hist_it == runner_.gdp_hist_slots.end() || !hist_it->second) {
                throw std::logic_error("NanoCohortBackend::capture_lane: missing GDP slot buffer for layer " +
                                       std::to_string(l));
            }
            const auto& ms = *ms_ptr;
            const auto& hs = *hist_it->second;
            const auto [mem_elems, hist_elems] = gdp_slot_elems(l, ms, hs);
            if (mem_elems == 0U || hist_elems == 0U ||
                size_t(lane + 1U) * mem_elems > ms.n || size_t(lane + 1U) * hist_elems > hs.n) {
                throw std::logic_error("NanoCohortBackend::capture_lane: GDP slot buffer dimension mismatch");
            }
            GdpLayerSlice slice;
            slice.layer = l;
            slice.mem.resize(mem_elems);
            slice.hist.resize(hist_elems);
            payload_bytes += (mem_elems + hist_elems) * sizeof(float);
            snap->gdp.push_back(std::move(slice));
        }

        const std::size_t r = static_cast<std::size_t>(rows);
        for (const auto& [l, as_ptr] : runner_.attn_cache_slots) {
            if (!as_ptr) {
                throw std::logic_error("NanoCohortBackend::capture_lane: null attention slot cache for layer " +
                                       std::to_string(l));
            }
            const auto& as = *as_ptr;
            if (lane >= as.slots || rows > as.capacity || as.d == 0U) {
                throw std::logic_error("NanoCohortBackend::capture_lane: attention cache slot bounds mismatch");
            }
            const std::size_t d_groups = (static_cast<std::size_t>(as.d) + 127U) >> 7U;
            const std::size_t kv_elems = r * 2U * as.d;
            const std::size_t kv_sc_elems = r * 2U * d_groups;
            if (kv_elems > as.kv_stride || kv_sc_elems > as.kv_sc_stride ||
                size_t(lane + 1U) * as.kv_stride > as.kv.n ||
                size_t(lane + 1U) * as.kv_sc_stride > as.kv_scales.n) {
                throw std::logic_error("NanoCohortBackend::capture_lane: attention KV stride mismatch");
            }
            AttnLayerSlice slice;
            slice.layer = l;
            slice.d = as.d;
            slice.m = as.m;
            slice.kv.resize(kv_elems);
            slice.kv_scales.resize(kv_sc_elems);
            payload_bytes += kv_elems * sizeof(gn::Byte) + kv_sc_elems * sizeof(float);
            if (as.m > 0U) {
                const std::size_t m_groups = (static_cast<std::size_t>(as.m) + 127U) >> 7U;
                const std::size_t idx_elems = r * as.m;
                const std::size_t idx_sc_elems = r * m_groups;
                if (idx_elems > as.idx_stride || idx_sc_elems > as.idx_sc_stride ||
                    size_t(lane + 1U) * as.idx_stride > as.index.n ||
                    size_t(lane + 1U) * as.idx_sc_stride > as.index_scales.n) {
                    throw std::logic_error("NanoCohortBackend::capture_lane: attention indexer stride mismatch");
                }
                slice.index.resize(idx_elems);
                slice.index_scales.resize(idx_sc_elems);
                payload_bytes += idx_elems * sizeof(gn::Byte) + idx_sc_elems * sizeof(float);
            }
            snap->attn.push_back(std::move(slice));
        }

        try {
            for (auto& slice : snap->gdp) {
                const auto& ms = *runner_.gdp_mem_slots.at(slice.layer);
                const auto& hs = *runner_.gdp_hist_slots.at(slice.layer);
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    slice.mem.data(), ms.p + size_t(lane) * slice.mem.size(),
                    slice.mem.size() * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToHost), runner_.stream));
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    slice.hist.data(), hs.p + size_t(lane) * slice.hist.size(),
                    slice.hist.size() * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToHost), runner_.stream));
            }
            for (auto& slice : snap->attn) {
                const auto& as = *runner_.attn_cache_slots.at(slice.layer);
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    slice.kv.data(), as.kv.p + size_t(lane) * as.kv_stride,
                    slice.kv.size() * sizeof(gn::Byte), STRIX_NANO_COHORT_API(MemcpyDeviceToHost), runner_.stream));
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    slice.kv_scales.data(), as.kv_scales.p + size_t(lane) * as.kv_sc_stride,
                    slice.kv_scales.size() * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToHost), runner_.stream));
                if (as.m > 0U) {
                    gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                        slice.index.data(), as.index.p + size_t(lane) * as.idx_stride,
                        slice.index.size() * sizeof(gn::Byte), STRIX_NANO_COHORT_API(MemcpyDeviceToHost), runner_.stream));
                    gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                        slice.index_scales.data(), as.index_scales.p + size_t(lane) * as.idx_sc_stride,
                        slice.index_scales.size() * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToHost), runner_.stream));
                }
            }
            gpu::check(STRIX_NANO_COHORT_API(StreamSynchronize)(runner_.stream));
        } catch (...) {
            (void)STRIX_NANO_COHORT_API(StreamSynchronize)(runner_.stream);
            throw;
        }
        snap->payload_bytes = payload_bytes;
        return {std::move(snap), payload_bytes};
    }

    [[nodiscard]] bool restore_lane(std::uint32_t lane, const session::RankState& state,
                                    std::uint64_t rows) override {
        check_lane(lane);
        if (last_group_count_ != 0U || !state.owner || rows == 0U || rows > max_positions_) {
            return false;
        }
        if (!std::get_deleter<LaneSnapshotDeleter>(state.owner)) {
            return false;
        }
        const auto* snap = static_cast<const LaneSnapshot*>(state.owner.get());
        if (snap->magic != LaneSnapshot::kMagic || snap->version != LaneSnapshot::kVersion ||
            snap->rows != rows || state.bytes != snap->payload_bytes) {
            return false;
        }
        if (snap->gdp.size() != runner_.gdp_mem_slots.size() ||
            snap->gdp.size() != runner_.gdp_hist_slots.size() ||
            snap->attn.size() != runner_.attn_cache_slots.size()) {
            return false;
        }

        // Validate every GDP and Attention layer dimension before mutating any device or host lane state.
        const std::size_t r = static_cast<std::size_t>(rows);
        std::uint64_t checked_bytes = 0U;
        for (const auto& slice : snap->gdp) {
            const auto mem_it = runner_.gdp_mem_slots.find(slice.layer);
            const auto hist_it = runner_.gdp_hist_slots.find(slice.layer);
            if (mem_it == runner_.gdp_mem_slots.end() || hist_it == runner_.gdp_hist_slots.end() ||
                !mem_it->second || !hist_it->second) {
                return false;
            }
            const auto& ms = *mem_it->second;
            const auto& hs = *hist_it->second;
            const auto [mem_elems, hist_elems] = gdp_slot_elems(slice.layer, ms, hs);
            if (mem_elems == 0U || hist_elems == 0U ||
                slice.mem.size() != mem_elems || slice.hist.size() != hist_elems ||
                size_t(lane + 1U) * mem_elems > ms.n || size_t(lane + 1U) * hist_elems > hs.n) {
                return false;
            }
            checked_bytes += (mem_elems + hist_elems) * sizeof(float);
        }
        for (const auto& slice : snap->attn) {
            const auto it = runner_.attn_cache_slots.find(slice.layer);
            if (it == runner_.attn_cache_slots.end() || !it->second) {
                return false;
            }
            const auto& as = *it->second;
            if (lane >= as.slots || rows > as.capacity || as.d == 0U ||
                slice.d != as.d || slice.m != as.m) {
                return false;
            }
            const std::size_t d_groups = (static_cast<std::size_t>(as.d) + 127U) >> 7U;
            const std::size_t kv_elems = r * 2U * as.d;
            const std::size_t kv_sc_elems = r * 2U * d_groups;
            if (slice.kv.size() != kv_elems || slice.kv_scales.size() != kv_sc_elems ||
                kv_elems > as.kv_stride || kv_sc_elems > as.kv_sc_stride ||
                size_t(lane + 1U) * as.kv_stride > as.kv.n ||
                size_t(lane + 1U) * as.kv_sc_stride > as.kv_scales.n) {
                return false;
            }
            checked_bytes += kv_elems * sizeof(gn::Byte) + kv_sc_elems * sizeof(float);
            if (as.m > 0U) {
                const std::size_t m_groups = (static_cast<std::size_t>(as.m) + 127U) >> 7U;
                const std::size_t idx_elems = r * as.m;
                const std::size_t idx_sc_elems = r * m_groups;
                if (slice.index.size() != idx_elems || slice.index_scales.size() != idx_sc_elems ||
                    idx_elems > as.idx_stride || idx_sc_elems > as.idx_sc_stride ||
                    size_t(lane + 1U) * as.idx_stride > as.index.n ||
                    size_t(lane + 1U) * as.idx_sc_stride > as.index_scales.n) {
                    return false;
                }
                checked_bytes += idx_elems * sizeof(gn::Byte) + idx_sc_elems * sizeof(float);
            } else if (!slice.index.empty() || !slice.index_scales.empty()) {
                return false;
            }
        }
        if (checked_bytes != snap->payload_bytes) {
            return false;
        }

        try {
            for (const auto& slice : snap->gdp) {
                auto& ms = *runner_.gdp_mem_slots.at(slice.layer);
                auto& hs = *runner_.gdp_hist_slots.at(slice.layer);
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    ms.p + size_t(lane) * slice.mem.size(), slice.mem.data(),
                    slice.mem.size() * sizeof(float), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    hs.p + size_t(lane) * slice.hist.size(), slice.hist.data(),
                    slice.hist.size() * sizeof(float), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
            }
            for (const auto& slice : snap->attn) {
                auto& as = *runner_.attn_cache_slots.at(slice.layer);
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    as.kv.p + size_t(lane) * as.kv_stride, slice.kv.data(),
                    slice.kv.size() * sizeof(gn::Byte), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    as.kv_scales.p + size_t(lane) * as.kv_sc_stride, slice.kv_scales.data(),
                    slice.kv_scales.size() * sizeof(float), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
                if (as.m > 0U) {
                    gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                        as.index.p + size_t(lane) * as.idx_stride, slice.index.data(),
                        slice.index.size() * sizeof(gn::Byte), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
                    gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                        as.index_scales.p + size_t(lane) * as.idx_sc_stride, slice.index_scales.data(),
                        slice.index_scales.size() * sizeof(float), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
                }
            }
            gpu::check(STRIX_NANO_COHORT_API(StreamSynchronize)(runner_.stream));
        } catch (...) {
            (void)STRIX_NANO_COHORT_API(StreamSynchronize)(runner_.stream);
            pos_[lane] = 0U;
            prefill_top_[lane] = 0U;
            has_prefill_top_[lane] = false;
            throw;
        }

        pos_[lane] = static_cast<unsigned>(rows);
        prefill_top_[lane] = snap->prefill_top;
        has_prefill_top_[lane] = snap->has_prefill_top;
        return true;
    }

private:
    friend struct NanoCohortBackendTestAccess;

    struct GdpLayerSlice {
        unsigned layer = 0U;
        std::vector<float> mem;
        std::vector<float> hist;
    };

    struct AttnLayerSlice {
        unsigned layer = 0U;
        unsigned d = 0U;
        unsigned m = 0U;
        std::vector<gn::Byte> kv;
        std::vector<float> kv_scales;
        std::vector<gn::Byte> index;
        std::vector<float> index_scales;
    };

    struct LaneSnapshot {
        static constexpr std::uint64_t kMagic = 0x4E414E4F4C414E45ULL; // "NANOLANE"
        static constexpr std::uint32_t kVersion = 1U;
        std::uint64_t magic = kMagic;
        std::uint32_t version = kVersion;
        std::uint64_t rows = 0U;
        std::uint32_t max_positions = 0U;
        std::uint32_t prefill_top = 0U;
        bool has_prefill_top = false;
        std::uint64_t payload_bytes = 0U;
        std::vector<GdpLayerSlice> gdp;
        std::vector<AttnLayerSlice> attn;
    };

    struct LaneSnapshotDeleter {
        void operator()(const LaneSnapshot* p) const noexcept { delete p; }
    };

    [[nodiscard]] std::pair<std::size_t, std::size_t> gdp_slot_elems(
        unsigned layer, const gpu::Buffer<float>& ms, const gpu::Buffer<float>& hs) const {
        if (const auto it = runner_.gdp_state.find(layer); it != runner_.gdp_state.end() && it->second) {
            return {it->second->memory.n, it->second->history.n};
        }
        const std::size_t denom = std::max<std::size_t>(runner_.concurrency, slots_);
        return {denom ? ms.n / denom : 0U, denom ? hs.n / denom : 0U};
    }
    void check_lane(std::uint32_t lane) const {
        if (lane >= slots_) {
            throw std::out_of_range("NanoCohortBackend: lane index out of range: " + std::to_string(lane));
        }
    }

    struct GraphBufferSnapshot {
        const void* pf_lanes = nullptr;
        const void* pf_w_bf16_tmp = nullptr;
#ifdef __HIPCC__
        const void* hip_x16_tmp = nullptr;
        const void* hip_x16_act = nullptr;
        const void* hip_a4_codes = nullptr;
        const void* hip_a4_u = nullptr;
        const void* hip_a4_base = nullptr;
        const void* hip_shortcut_x16 = nullptr;
#ifdef STRIX_NANO_USE_HIPBLAS
        const void* cublas_c_bf16 = nullptr;
        std::array<const void*, gn::CublasCtx::kMoeStreams> cublas_moe_c_bf16{};
#endif
#else
        const void* pf_y_cat = nullptr;
        const void* gdp_wy_w = nullptr;
#endif
        bool operator==(const GraphBufferSnapshot&) const = default;
    };

    [[nodiscard]] GraphBufferSnapshot snapshot_graph_buffers() const noexcept {
        GraphBufferSnapshot s{};
        s.pf_lanes = runner_.pf.lanes ? runner_.pf.lanes->p : nullptr;
        s.pf_w_bf16_tmp = runner_.pf.w_bf16_tmp ? runner_.pf.w_bf16_tmp->p : nullptr;
#ifdef __HIPCC__
        s.hip_x16_tmp = runner_.pf.hip_x16_tmp ? runner_.pf.hip_x16_tmp->p : nullptr;
        s.hip_x16_act = runner_.pf.hip_x16_act ? runner_.pf.hip_x16_act->p : nullptr;
        s.hip_a4_codes = runner_.pf.hip_a4_codes ? runner_.pf.hip_a4_codes->p : nullptr;
        s.hip_a4_u = runner_.pf.hip_a4_u ? runner_.pf.hip_a4_u->p : nullptr;
        s.hip_a4_base = runner_.pf.hip_a4_base ? runner_.pf.hip_a4_base->p : nullptr;
        s.hip_shortcut_x16 = runner_.pf.hip_shortcut_x16 ? runner_.pf.hip_shortcut_x16->p : nullptr;
#ifdef STRIX_NANO_USE_HIPBLAS
        s.cublas_c_bf16 = runner_.cublas.c_bf16;
        for (int i = 0; i < gn::CublasCtx::kMoeStreams; ++i) {
            s.cublas_moe_c_bf16[static_cast<std::size_t>(i)] = runner_.cublas.moe_c_bf16[i];
        }
#endif
#else
        s.pf_y_cat = runner_.pf_y_cat ? runner_.pf_y_cat->p : nullptr;
        s.gdp_wy_w = runner_.pf.gdp_wy_W ? runner_.pf.gdp_wy_W->p : nullptr;
#endif
        return s;
    }

    void copy_slot_to_single_state(unsigned slot, unsigned live_rows) {
        for (const auto& [l, st] : runner_.gdp_state) {
            auto& ms = *runner_.gdp_mem_slots.at(l);
            auto& hs = *runner_.gdp_hist_slots.at(l);
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                st->memory.p, ms.p + size_t(slot) * st->memory.n,
                st->memory.n * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
            st->reset_phase(runner_.stream);
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                st->history.p, hs.p + size_t(slot) * st->history.n,
                st->history.n * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
        }
        if (mtp_) {
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                runner_.mtp_prev_h.p, runner_.mtp_prev_h_slots->p + size_t(slot) * runner_.cfg.hidden,
                runner_.cfg.hidden * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
            if (live_rows > 0U && runner_.mtp_drafter->attn_cache && runner_.mtp_drafter->attn_cache_slots) {
                auto& ac = *runner_.mtp_drafter->attn_cache;
                auto& as = *runner_.mtp_drafter->attn_cache_slots;
                const std::size_t rows = std::min<std::size_t>(live_rows, as.capacity);
                if (rows > 0U) {
                    const std::size_t d_groups = (static_cast<std::size_t>(as.d) + 127U) >> 7U;
                    const std::size_t kv_elems = rows * 2U * as.d;
                    const std::size_t kv_sc_elems = rows * 2U * d_groups;
                    gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                        ac.kv.p, as.kv.p + size_t(slot) * as.kv_stride,
                        kv_elems * sizeof(gn::Byte), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
                    gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                        ac.kv_scales.p, as.kv_scales.p + size_t(slot) * as.kv_sc_stride,
                        kv_sc_elems * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
                    if (as.m > 0U) {
                        const std::size_t m_groups = (static_cast<std::size_t>(as.m) + 127U) >> 7U;
                        const std::size_t idx_elems = rows * as.m;
                        const std::size_t idx_sc_elems = rows * m_groups;
                        gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                            ac.index.p, as.index.p + size_t(slot) * as.idx_stride,
                            idx_elems * sizeof(gn::Byte), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
                        gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                            ac.index_scales.p, as.index_scales.p + size_t(slot) * as.idx_sc_stride,
                            idx_sc_elems * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
                    }
                }
            }
        }
        if (live_rows == 0U) return;
        for (const auto& [l, ac] : runner_.attn_cache) {
            auto& as = *runner_.attn_cache_slots.at(l);
            const std::size_t rows = std::min<std::size_t>(live_rows, as.capacity);
            if (rows == 0U) continue;
            const std::size_t d_groups = (static_cast<std::size_t>(as.d) + 127U) >> 7U;
            const std::size_t kv_elems = rows * 2U * as.d;
            const std::size_t kv_sc_elems = rows * 2U * d_groups;
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                ac->kv.p, as.kv.p + size_t(slot) * as.kv_stride,
                kv_elems * sizeof(gn::Byte), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                ac->kv_scales.p, as.kv_scales.p + size_t(slot) * as.kv_sc_stride,
                kv_sc_elems * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
            if (as.m > 0U) {
                const std::size_t m_groups = (static_cast<std::size_t>(as.m) + 127U) >> 7U;
                const std::size_t idx_elems = rows * as.m;
                const std::size_t idx_sc_elems = rows * m_groups;
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    ac->index.p, as.index.p + size_t(slot) * as.idx_stride,
                    idx_elems * sizeof(gn::Byte), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    ac->index_scales.p, as.index_scales.p + size_t(slot) * as.idx_sc_stride,
                    idx_sc_elems * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
            }
        }
    }

    void copy_single_state_to_slot(unsigned slot, unsigned start_row, unsigned row_count) {
        for (const auto& [l, st] : runner_.gdp_state) {
            auto& ms = *runner_.gdp_mem_slots.at(l);
            auto& hs = *runner_.gdp_hist_slots.at(l);
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                ms.p + size_t(slot) * st->memory.n, st->memory.p,
                st->memory.n * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
            st->canonicalize(runner_.stream);
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                hs.p + size_t(slot) * st->history.n, st->history.p,
                st->history.n * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
        }
        if (mtp_) {
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                runner_.mtp_prev_h_slots->p + size_t(slot) * runner_.cfg.hidden, runner_.mtp_prev_h.p,
                runner_.cfg.hidden * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
            if (row_count > 0U && runner_.mtp_drafter->attn_cache && runner_.mtp_drafter->attn_cache_slots) {
                auto& ac = *runner_.mtp_drafter->attn_cache;
                auto& as = *runner_.mtp_drafter->attn_cache_slots;
                const std::size_t r0 = std::min<std::size_t>(start_row, as.capacity);
                const std::size_t rows = std::min<std::size_t>(row_count, as.capacity - r0);
                if (rows > 0U) {
                    const std::size_t d_groups = (static_cast<std::size_t>(as.d) + 127U) >> 7U;
                    const std::size_t kv_row = 2U * static_cast<std::size_t>(as.d);
                    const std::size_t kv_sc_row = 2U * d_groups;
                    gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                        as.kv.p + size_t(slot) * as.kv_stride + r0 * kv_row, ac.kv.p + r0 * kv_row,
                        rows * kv_row * sizeof(gn::Byte), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
                    gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                        as.kv_scales.p + size_t(slot) * as.kv_sc_stride + r0 * kv_sc_row, ac.kv_scales.p + r0 * kv_sc_row,
                        rows * kv_sc_row * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
                    if (as.m > 0U) {
                        const std::size_t m_groups = (static_cast<std::size_t>(as.m) + 127U) >> 7U;
                        const std::size_t idx_row = static_cast<std::size_t>(as.m);
                        const std::size_t idx_sc_row = m_groups;
                        gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                            as.index.p + size_t(slot) * as.idx_stride + r0 * idx_row, ac.index.p + r0 * idx_row,
                            rows * idx_row * sizeof(gn::Byte), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
                        gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                            as.index_scales.p + size_t(slot) * as.idx_sc_stride + r0 * idx_sc_row,
                            ac.index_scales.p + r0 * idx_sc_row,
                            rows * idx_sc_row * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
                    }
                }
            }
        }
        if (row_count == 0U) return;
        for (const auto& [l, ac] : runner_.attn_cache) {
            auto& as = *runner_.attn_cache_slots.at(l);
            const std::size_t r0 = std::min<std::size_t>(start_row, as.capacity);
            const std::size_t rows = std::min<std::size_t>(row_count, as.capacity - r0);
            if (rows == 0U) continue;
            const std::size_t d_groups = (static_cast<std::size_t>(as.d) + 127U) >> 7U;
            const std::size_t kv_row = 2U * static_cast<std::size_t>(as.d);
            const std::size_t kv_sc_row = 2U * d_groups;
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                as.kv.p + size_t(slot) * as.kv_stride + r0 * kv_row, ac->kv.p + r0 * kv_row,
                rows * kv_row * sizeof(gn::Byte), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                as.kv_scales.p + size_t(slot) * as.kv_sc_stride + r0 * kv_sc_row, ac->kv_scales.p + r0 * kv_sc_row,
                rows * kv_sc_row * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
            if (as.m > 0U) {
                const std::size_t m_groups = (static_cast<std::size_t>(as.m) + 127U) >> 7U;
                const std::size_t idx_row = static_cast<std::size_t>(as.m);
                const std::size_t idx_sc_row = m_groups;
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    as.index.p + size_t(slot) * as.idx_stride + r0 * idx_row, ac->index.p + r0 * idx_row,
                    rows * idx_row * sizeof(gn::Byte), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    as.index_scales.p + size_t(slot) * as.idx_sc_stride + r0 * idx_sc_row,
                    ac->index_scales.p + r0 * idx_sc_row,
                    rows * idx_sc_row * sizeof(float), STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
            }
        }
    }

    void enqueue_prefill_chunk(std::span<const std::uint32_t> ids, const unsigned* position) {
        gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
            runner_.pf.d_tok_ids->p, ids.data(), ids.size_bytes(),
            STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
        gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
            runner_.d_pos.p, position, sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
        runner_.forward_batch_device(static_cast<unsigned>(ids.size()), runner_.d_pos.p, false);
        if (mtp_) {
            runner_.warm_mtp_chunk(*position, static_cast<unsigned>(ids.size()), mtp_pre_norm_, mtp_h_first_);
        }
    }

    void prefill_impl(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first, bool compute_top) {
        check_lane(lane);
        if (tokens.empty()) {
            throw std::invalid_argument("NanoCohortBackend::prefill: empty token span");
        }
        if (first) {
            runner_.reset_recurrent_state();
            pos_[lane] = 0U;
            prefill_top_[lane] = 0U;
            has_prefill_top_[lane] = false;
        } else {
            copy_slot_to_single_state(lane, pos_[lane]);
        }

        const unsigned start_pos = pos_[lane];
        unsigned pos = start_pos;
        if (static_cast<std::uint64_t>(pos) + tokens.size() > max_positions_) {
            throw std::invalid_argument("NanoCohortBackend::prefill: prompt exceeds max_positions");
        }

        const unsigned chunk = std::max(1U, runner_.prefill_chunk);
        const std::size_t n_chunks = (tokens.size() + chunk - 1U) / chunk;
        prefill_chunk_pos_.resize(n_chunks);
        try {
            std::size_t chunk_idx = 0U;
            for (std::size_t off = 0; off < tokens.size(); off += chunk, ++chunk_idx) {
                const auto t = static_cast<unsigned>(std::min<std::size_t>(chunk, tokens.size() - off));
                prefill_chunk_pos_[chunk_idx] = pos;
                enqueue_prefill_chunk(tokens.subspan(off, t), &prefill_chunk_pos_[chunk_idx]);
                pos += t;
            }

            if (compute_top) {
                runner_.argmax_single_device(runner_.x_buf.p, runner_.d_batch_best_id.p);
                unsigned next_id = 0U;
                unsigned bad = 0U;
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    &next_id, runner_.d_batch_best_id.p,
                    sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyDeviceToHost), runner_.stream));
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    &bad, runner_.bad_flag.p,
                    sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyDeviceToHost), runner_.stream));
                gpu::check(STRIX_NANO_COHORT_API(StreamSynchronize)(runner_.stream));
                if (bad != 0U) {
                    throw std::runtime_error("NanoCohortBackend: non-finite logits on prefill");
                }
                prefill_top_[lane] = next_id;
                has_prefill_top_[lane] = true;
            } else {
                // Synchronize so async H2D from `tokens` and `prefill_chunk_pos_` completes
                // before returning to the caller.
                gpu::check(STRIX_NANO_COHORT_API(StreamSynchronize)(runner_.stream));
                prefill_top_[lane] = 0U;
                has_prefill_top_[lane] = false;
            }
        } catch (...) {
            (void)STRIX_NANO_COHORT_API(StreamSynchronize)(runner_.stream);
            throw;
        }

        copy_single_state_to_slot(lane, start_pos, pos - start_pos);
        pos_[lane] = pos;
    }

    struct FreePinned {
        void operator()(unsigned* ptr) const noexcept {
#ifdef __HIPCC__
            (void)hipHostFree(ptr);
#else
            (void)cudaFreeHost(ptr);
#endif
        }
    };

    using Clock = std::chrono::steady_clock;
    Clock::time_point stamp() const {
        return timing_ ? Clock::now() : Clock::time_point{};
    }

    unsigned read_decode(unsigned active, unsigned width, Clock::time_point start,
                         Clock::time_point staged) {
        const auto& packed = runner_.d_batch_best_id;
        gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
            readback_.get(), packed.p, packed.n * sizeof(unsigned),
            STRIX_NANO_COHORT_API(MemcpyDeviceToHost), runner_.stream));
        const auto submitted = stamp();
        gpu::check(STRIX_NANO_COHORT_API(StreamSynchronize)(runner_.stream));
        if (timing_) {
            const auto done = Clock::now();
            const auto us = [](Clock::duration d) {
                return std::chrono::duration<double, std::micro>(d).count();
            };
            // Host intervals only. The fence includes outstanding stream work.
            const double gap = last_fence_ == Clock::time_point{} ? 0.0 : us(start - last_fence_);
            last_fence_ = done;
            std::fprintf(stderr, "nano-cohort-step active=%u width=%u staging_us=%.3f "
                         "submit_us=%.3f fence_us=%.3f host_gap_us=%.3f\n",
                         active, width, us(staged - start), us(submitted - staged),
                         us(done - submitted), gap);
        }
        return readback_[runner_.argmax_batch_cap];
    }

    void verify_single(std::uint32_t lane, std::uint32_t tok, std::uint32_t& out_top) {
        const auto start = stamp();
        const unsigned u_pos = pos_[lane];
        copy_slot_to_single_state(lane, u_pos);
        slot_tok_[0] = tok;
        slot_pos_[0] = u_pos;
        unsigned bad = 0U;
        try {
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                runner_.pf.d_tok_ids->p, &slot_tok_[0],
                sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                runner_.d_pos.p, &slot_pos_[0],
                sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
            const auto staged = stamp();
            if (mtp_ && u_pos > 0U && !warmed_[lane]) {
                runner_.warm_mtp_boundary(u_pos, mtp_h_first_);
            }
            if (runner_.use_graph) {
                const exec::GraphRouteScope route(exec::GraphRoute::plain);
                const auto snap = snapshot_graph_buffers();
                if (runner_.decode_graph.captured && (!decode_graph_ptrs_valid_ || snap != decode_graph_ptrs_)) {
                    exec::record_graph_pointer_reset();
                    runner_.decode_graph.reset();
                    decode_graph_ptrs_valid_ = false;
                }
                runner_.decode_graph.launch(runner_.stream, [&]() {
                    runner_.forward_batch_device(1U, runner_.d_pos.p, false);
                    runner_.argmax_single_device(runner_.x_buf.p, runner_.d_batch_best_id.p);
                });
                decode_graph_ptrs_ = snapshot_graph_buffers();
                decode_graph_ptrs_valid_ = true;
            } else {
                runner_.forward_batch_device(1U, runner_.d_pos.p, false);
                runner_.argmax_single_device(runner_.x_buf.p, runner_.d_batch_best_id.p);
            }
            if (mtp_) {
                const float* hv = mtp_pre_norm_ ? runner_.pf.h_raw_all->p : runner_.pf.h_all->p;
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    runner_.mtp_prev_h.p, hv, runner_.cfg.hidden * sizeof(float),
                    STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
            }
            bad = read_decode(1U, 1U, start, staged);
        } catch (...) {
            (void)STRIX_NANO_COHORT_API(StreamSynchronize)(runner_.stream);
            throw;
        }
        if (bad != 0U) {
            throw std::runtime_error("NanoCohortBackend: non-finite logits at single-lane decode");
        }
        copy_single_state_to_slot(lane, u_pos, 1U);
        pos_[lane] = u_pos + 1U;
        warmed_[lane] = 0U;
        proposed_[lane] = 0U;
        prefill_top_[lane] = 0U;
        has_prefill_top_[lane] = false;
        out_top = readback_[0];
    }

    [[nodiscard]] bool verify2_eligible_lanes(std::span<const std::uint32_t> active) const {
        if (active.empty() || active.size() > slots_) return false;
        std::array<std::uint8_t, kMaxSlots> seen{};
        for (const std::uint32_t lane : active) {
            if (lane >= active.size() || seen[lane]) return false;
            if (pos_[lane] == 0U || pos_[lane] + 2U > max_positions_) return false;
            seen[lane] = 1U;
        }
        return true;
    }

    void verify_pair_rows(std::span<const sv::CohortGroup> groups,
                          std::span<const std::uint32_t> tokens,
                          std::span<std::uint32_t> top) {
        const auto start = stamp();
        const auto n = static_cast<unsigned>(groups.size());
        if (n == 0U || n > slots_) {
            throw std::invalid_argument("NanoCohortBackend::verify_pair_rows: invalid group count");
        }
        std::fill_n(slot_active_.begin(), n, 0U);
        for (const auto& g : groups) {
            if (g.lane >= n || slot_active_[g.lane]) {
                throw std::logic_error("NanoCohortBackend::verify_pair_rows: active lanes must be exact 0..n-1");
            }
            if (pos_[g.lane] == 0U || pos_[g.lane] + 2U > max_positions_) {
                throw std::runtime_error("NanoCohortBackend::verify_pair_rows: lane position out of verify2 bounds");
            }
            slot_active_[g.lane] = 1U;
        }

        bool any_unwarmed = false;
        std::size_t off = 0U;
        for (const auto& g : groups) {
            const std::uint32_t s = g.lane;
            slot_tok_[s] = tokens[off];
            // One-row lane fills row 1 with a dummy token (Invariant 2); output is ignored.
            draft_[s] = (g.rows == 2U) ? tokens[off + 1U] : 0U;
            slot_pos_[s] = pos_[s];
            const bool need_warm = !warmed_[s];
            warm_mask_[s] = need_warm ? 1U : 0U;
            any_unwarmed = any_unwarmed || need_warm;
            off += g.rows;
        }

        unsigned bad = 0U;
        try {
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                runner_.d_slot_tok_ids->p, slot_tok_.data(),
                n * sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                runner_.d_slot_draft_ids->p, draft_.data(),
                n * sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                runner_.d_pos_slots->p, slot_pos_.data(),
                n * sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
            if (any_unwarmed) {
                gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                    runner_.d_slot_accept->p, warm_mask_.data(),
                    n * sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
                runner_.warm_mtp_prev_multislot(n, runner_.d_slot_tok_ids->p, runner_.d_pos_slots->p,
                                                runner_.d_slot_accept->p, mtp_h_first_);
            }
            const auto staged = stamp();
            runner_.multislot_mtp_verify_body(n);
            bad = read_decode(n, 2U * n, start, staged);
        } catch (...) {
            (void)STRIX_NANO_COHORT_API(StreamSynchronize)(runner_.stream);
            throw;
        }
        if (bad != 0U) {
            throw std::runtime_error("NanoCohortBackend: non-finite logits at verify2");
        }

        off = 0U;
        for (const auto& g : groups) {
            const std::uint32_t s = g.lane;
            top[off] = readback_[2U * s];
            if (g.rows == 2U) {
                top[off + 1U] = readback_[2U * s + 1U];
            }
            off += g.rows;
        }
        staged_.assign(groups.begin(), groups.end());
        staged_width_ = n;
        std::fill(warmed_.begin(), warmed_.end(), 0U);
        std::fill(proposed_.begin(), proposed_.end(), 0U);
    }

    void verify_multislot(std::span<const sv::CohortGroup> groups,
                          std::span<const std::uint32_t> tokens,
                          std::span<std::uint32_t> top) {
        const auto start = stamp();
        std::uint32_t max_lane = 0U;
        for (const auto& g : groups) {
            if (g.lane > max_lane) max_lane = g.lane;
        }
        const unsigned width = max_lane + 1U;

        std::fill_n(slot_tok_.begin(), width, 0U);
        std::fill_n(slot_pos_.begin(), width, 0U);
        std::fill_n(slot_active_.begin(), width, 0U);
        for (std::size_t i = 0; i < groups.size(); ++i) {
            const std::uint32_t lane = groups[i].lane;
            slot_active_[lane] = 1U;
            slot_tok_[lane] = tokens[i];
            slot_pos_[lane] = pos_[lane];
        }
        for (unsigned s = 0U; s < width; ++s) {
            if (!slot_active_[s] && pos_[s] != 0U) {
                throw std::logic_error("NanoCohortBackend::verify_multislot: gap slot " + std::to_string(s) +
                                       " has live pos=" + std::to_string(pos_[s]));
            }
        }

        unsigned bad = 0U;
        try {
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                runner_.pf.d_tok_ids->p, slot_tok_.data(),
                width * sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
            gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                runner_.d_pos_slots->p, slot_pos_.data(),
                width * sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
            const auto staged = stamp();

            if (mtp_) {
                bool any_unwarmed = false;
                std::fill_n(warm_mask_.begin(), width, 0U);
                for (unsigned s = 0U; s < width; ++s) {
                    if (slot_active_[s] && pos_[s] > 0U && !warmed_[s]) {
                        warm_mask_[s] = 1U;
                        any_unwarmed = true;
                    }
                }
                if (any_unwarmed) {
                    gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                        runner_.d_slot_tok_ids->p, slot_tok_.data(),
                        width * sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
                    gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                        runner_.d_slot_accept->p, warm_mask_.data(),
                        width * sizeof(unsigned), STRIX_NANO_COHORT_API(MemcpyHostToDevice), runner_.stream));
                    runner_.warm_mtp_prev_multislot(width, runner_.d_slot_tok_ids->p, runner_.d_pos_slots->p,
                                                    runner_.d_slot_accept->p, mtp_h_first_);
                }
            }

            // Replay multislot_decode_graph for any full-width batch (slots_ in 2..64).
            // For slots_ > 8U, run one uncaptured warmup step before capture so lazy scratch
            // buffers (pf.w_bf16_tmp, pf_y_cat, fp8_soa_cache, hip_x16_tmp/act, cublas.c_bf16)
            // are allocated outside stream capture; invalidate and re-capture if a subsequent
            // prefill reallocates any tracked scratch buffer.
            bool graph_width = width == slots_;
#ifdef __HIPCC__
            // Avoid evicting the full graph for a single admission/tail step.
            // Keep the actual width so trailing live lanes are never touched.
            graph_width |= width <= 8U && width == previous_width_;
            previous_width_ = width;
#endif
            if (runner_.use_graph && graph_width) {
                if (width > 8U && !multislot_graph_warmed_) {
                    runner_.forward_multislot_device(width, runner_.d_pos_slots->p);
                    runner_.argmax_batch_device(runner_.pf.h_all->p, width);
                    multislot_graph_warmed_ = true;
                } else {
                    const exec::GraphRouteScope route(exec::GraphRoute::cohort);
                    const auto snap = snapshot_graph_buffers();
                    if (runner_.multislot_decode_graph.captured) {
                        if (snap != multislot_graph_ptrs_) {
                            exec::record_graph_pointer_reset();
                            evicted_width_ = 0U;
                            runner_.multislot_decode_graph.reset();
                        } else if (multislot_graph_width_ != width) {
                            // Match WidthGraphLru with capacity one.
                            exec::record_graph_eviction();
                            if (width == evicted_width_) exec::record_graph_recapture();
                            evicted_width_ = multislot_graph_width_;
                            runner_.multislot_decode_graph.reset();
                        }
                    }
                    runner_.multislot_decode_graph.launch(runner_.stream, [&]() {
                        runner_.forward_multislot_device(width, runner_.d_pos_slots->p);
                        runner_.argmax_batch_device(runner_.pf.h_all->p, width);
                    });
                    multislot_graph_ptrs_ = snapshot_graph_buffers();
                    multislot_graph_width_ = width;
                }
            } else {
                runner_.forward_multislot_device(width, runner_.d_pos_slots->p);
                runner_.argmax_batch_device(runner_.pf.h_all->p, width);
            }

            if (mtp_) {
                const float* hv = mtp_pre_norm_ ? runner_.pf.h_raw_all->p : runner_.pf.h_all->p;
                const std::size_t row_bytes = static_cast<std::size_t>(runner_.cfg.hidden) * sizeof(float);
                for (const auto& g : groups) {
                    const std::uint32_t lane = g.lane;
                    gpu::check(STRIX_NANO_COHORT_API(MemcpyAsync)(
                        runner_.mtp_prev_h_slots->p + size_t(lane) * runner_.cfg.hidden,
                        hv + size_t(lane) * runner_.cfg.hidden,
                        row_bytes, STRIX_NANO_COHORT_API(MemcpyDeviceToDevice), runner_.stream));
                }
            }

            bad = read_decode(static_cast<unsigned>(groups.size()), width, start, staged);
        } catch (...) {
            (void)STRIX_NANO_COHORT_API(StreamSynchronize)(runner_.stream);
            throw;
        }
        if (bad != 0U) {
            throw std::runtime_error("NanoCohortBackend: non-finite logits at multislot decode");
        }

        for (std::size_t i = 0; i < groups.size(); ++i) {
            const std::uint32_t lane = groups[i].lane;
            top[i] = readback_[lane];
            pos_[lane] += 1U;
            warmed_[lane] = 0U;
            proposed_[lane] = 0U;
            prefill_top_[lane] = 0U;
            has_prefill_top_[lane] = false;
        }
    }

    gn::NanoRunner& runner_;
    std::uint32_t slots_;
    std::uint32_t max_positions_;
    const bool mtp_;
    const bool mtp_h_first_;
    const bool mtp_pre_norm_;
    std::vector<unsigned> pos_;
    std::vector<std::uint32_t> prefill_top_;
    std::vector<bool> has_prefill_top_;
    std::vector<unsigned> prefill_chunk_pos_;
    std::vector<unsigned> slot_tok_;
    std::vector<unsigned> slot_pos_;
    std::vector<std::uint8_t> slot_active_;
    std::vector<unsigned> draft_;
    std::vector<unsigned> accept_;
    std::vector<unsigned> warm_mask_;
    std::vector<std::uint8_t> warmed_;
    std::vector<std::uint8_t> proposed_;
    std::vector<sv::CohortGroup> staged_;
    unsigned staged_width_ = 0U;
    std::unique_ptr<unsigned[], FreePinned> readback_;
    const bool timing_ = strix::envcfg::flag("STRIX_NANO_COHORT_TIMING", false);
    Clock::time_point last_fence_{};
    unsigned evicted_width_ = 0U;
    GraphBufferSnapshot decode_graph_ptrs_{};
    bool decode_graph_ptrs_valid_ = false;
    GraphBufferSnapshot multislot_graph_ptrs_{};
    unsigned multislot_graph_width_ = 0U;
#ifdef __HIPCC__
    unsigned previous_width_ = 0U;
#endif
    bool multislot_graph_warmed_ = false;
    std::size_t last_group_count_ = 0U;
};

} // namespace strix::nemochonk::nano_serve
