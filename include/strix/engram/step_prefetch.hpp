#pragma once

// Token-time multi-ordinal asynchronous Engram prefetch over RowReader + StepWorker.
//
// Schedules a step's or verify window's local Engram layers in two stages on one persistent
// background thread (StepWorker):
//   Stage 1: first local Engram ordinal (e.g. Hy4 layer 1 / ordinal 0), published immediately
//            so layer 1 wakes as soon as its shard finishes while layer 0 runs on the GPU.
//   Stage 2: remaining local ordinals (e.g. Hy4 layers 11/21/31 / ordinals 1..3) submitted in
//            one combined RowReader batch so multi-shard io_uring fetches all shards concurrently
//            while layers 1..10 run on the GPU, then scattered into each ordinal's pinned slot.
//
// Also supports optional single-token bonus-anchor prefetch (started before neural drafting such
// as MTP/DFly2 and consumed by the next step or verify pass when (pos, ngram_tail) matches;
// uses read_speculative so unused prefetches never pollute PayloadCache).
//
// Watermarks published via the caller's Publish callback (e.g. HipHostReady::publish) are
// strictly monotonically increasing and are ALWAYS published to the job's final watermark even
// when RowReader throws (after zeroing unwritten slices), so device stream waits never deadlock.
//
// Vendor-free, host-only.

#include "strix/engram/row_reader.hpp"
#include "strix/engram/step_worker.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::engram {

class StepPrefetch {
public:
    struct OrdinalTarget {
        std::uint32_t ordinal = 0;
        std::uint8_t* dst = nullptr;       // pinned host base for row 0 of this ordinal
        std::size_t row_stride_bytes = 0;  // byte stride between consecutive rows r in dst
    };

    struct BonusKey {
        std::uint32_t position = 0;
        std::uint32_t ngram_len = 0;
        std::array<std::uint32_t, 8> tail{};  // tokens [pos - ngram_len + 1 .. pos]
        std::uint32_t ord_begin = 0;
        std::uint32_t ord_count = 0;
        std::uint32_t ord_step = 1;  // 1 = contiguous local ordinals; 2 = TP2 parity-sharded ({0,2} or {1,3})
        bool operator==(const BonusKey&) const = default;
    };

    struct StepPlan {
        RowReader* reader = nullptr;
        std::uint32_t rows = 0;
        std::uint32_t heads = 0;
        std::size_t raw_row_bytes = 0;
        bool speculative = false;
        std::uint32_t row_begin = 0;       // 0 normally; 1 if row 0 was filled from bonus prefetch
        bool has_inactive_row = false;
        std::vector<std::uint8_t> row_active;  // empty = all rows active; else size == rows (1 active, 0 pad)
        std::vector<OrdinalTarget> ordinals;   // local ordinals in ascending layer order
        // Active rows [row_begin..rows) for ordinals[0] in [active_row][head] order.
        std::vector<RowRequest> stage1_requests;
        // Active rows [row_begin..rows) for ordinals[1..M-1] in [active_row][k][head] order.
        std::vector<RowRequest> stage2_requests;
    };

    // RAII handle for one active step/verify prefetch job.
    // On normal completion call finish() after the GPU stream finishes (rethrows any reader error).
    // On early exit / exception unwind, destructor joins the worker first (guaranteeing the final
    // watermark is published so stream waits cannot hang), then runs optional on_unwind (e.g. stream sync).
    class Scope {
    public:
        Scope() = default;
        Scope(StepWorker::Active active, std::uint32_t first_ordinal,
              std::uint64_t stage1_seq, std::uint64_t stage2_seq,
              std::function<void()> on_unwind = {}) noexcept
            : active_(std::move(active)),
              first_ordinal_(first_ordinal),
              stage1_seq_(stage1_seq),
              stage2_seq_(stage2_seq),
              on_unwind_(std::move(on_unwind)) {}

        Scope(Scope&& other) noexcept
            : active_(std::move(other.active_)),
              first_ordinal_(other.first_ordinal_),
              stage1_seq_(std::exchange(other.stage1_seq_, 0U)),
              stage2_seq_(std::exchange(other.stage2_seq_, 0U)),
              on_unwind_(std::move(other.on_unwind_)) {}

        Scope& operator=(Scope&& other) noexcept {
            if (this != &other) {
                unwind_noexcept();
                active_ = std::move(other.active_);
                first_ordinal_ = other.first_ordinal_;
                stage1_seq_ = std::exchange(other.stage1_seq_, 0U);
                stage2_seq_ = std::exchange(other.stage2_seq_, 0U);
                on_unwind_ = std::move(other.on_unwind_);
            }
            return *this;
        }

        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

        ~Scope() { unwind_noexcept(); }

        [[nodiscard]] bool active() const noexcept { return active_.active(); }

        // Watermark required before reading `ordinal`'s pinned host slice (0 if no async job is active).
        [[nodiscard]] std::uint64_t wait_seq(std::uint32_t ordinal) const noexcept {
            if (!active_.active()) return 0U;
            return ordinal == first_ordinal_ ? stage1_seq_ : stage2_seq_;
        }

        // Waits for the worker job to complete and rethrows any RowReader exception.
        void finish() {
            on_unwind_ = {};
            active_.finish();
        }

    private:
        void unwind_noexcept() noexcept {
            const bool had_active = active_.active();
            active_ = {};  // joins StepWorker::Active noexcept -> guarantees final watermark published
            if (had_active && on_unwind_) {
                try {
                    on_unwind_();
                } catch (...) {}
            }
            on_unwind_ = {};
        }

        StepWorker::Active active_;
        std::uint32_t first_ordinal_ = 0;
        std::uint64_t stage1_seq_ = 0;
        std::uint64_t stage2_seq_ = 0;
        std::function<void()> on_unwind_;
    };

    StepPrefetch() = default;
    ~StepPrefetch() { stop(); }
    StepPrefetch(const StepPrefetch&) = delete;
    StepPrefetch& operator=(const StepPrefetch&) = delete;

    // Starts a 2-stage async read for `plan` on the persistent StepWorker.
    // Cancels any pending bonus job before starting. Returns an inactive Scope if no rows need reading.
    [[nodiscard]] Scope start(StepPlan plan, std::function<void(std::uint64_t)> publish,
                              std::function<void()> on_unwind = {}) {
        cancel_bonus();
        if (plan.ordinals.empty() || plan.row_begin >= plan.rows) return {};
        if (!plan.reader || plan.heads == 0U || plan.raw_row_bytes == 0U)
            throw std::invalid_argument("engram StepPrefetch: invalid plan");
        if (plan.reader->row_bytes() != plan.raw_row_bytes)
            throw std::invalid_argument("engram StepPrefetch: raw_row_bytes disagrees with RowReader");
        if (plan.stage1_requests.empty() && plan.stage2_requests.empty()) return {};
        const std::size_t rem_ords = plan.ordinals.size() > 1U ? plan.ordinals.size() - 1U : 0U;
        if (!plan.has_inactive_row) {
            const std::size_t active_rows = plan.rows - plan.row_begin;
            if (plan.stage1_requests.size() != active_rows * plan.heads)
                throw std::invalid_argument("engram StepPrefetch: stage1 request count mismatch");
            if (plan.stage2_requests.size() != active_rows * rem_ords * plan.heads)
                throw std::invalid_argument("engram StepPrefetch: stage2 request count mismatch");
        } else {
            if (!plan.row_active.empty() && plan.row_active.size() != plan.rows)
                throw std::invalid_argument("engram StepPrefetch: row_active size mismatch");
            std::size_t active_rows = 0;
            for (std::uint32_t r = plan.row_begin; r < plan.rows; ++r)
                if (row_is_active(plan, r)) ++active_rows;
            if (plan.stage1_requests.size() != active_rows * plan.heads)
                throw std::invalid_argument("engram StepPrefetch: masked stage1 request count mismatch");
            if (plan.stage2_requests.size() != active_rows * rem_ords * plan.heads)
                throw std::invalid_argument("engram StepPrefetch: masked stage2 request count mismatch");
        }

        const std::uint64_t seq1 = ++seq_;
        const std::uint64_t seq2 = ++seq_;
        const std::uint32_t first_ord = plan.ordinals.front().ordinal;
        plan_ = std::move(plan);

        auto active = worker_.start([this, pub = std::move(publish), seq1, seq2](StepWorker& w) {
            execute_plan(w, pub, seq1, seq2);
        });
        return Scope(std::move(active), first_ord, seq1, seq2, std::move(on_unwind));
    }

    // Starts a single-token speculative bonus-anchor prefetch across all local ordinals.
    // `requests` must contain `key.ord_count * heads` requests in [ord_idx][head] order.
    void start_bonus(RowReader& reader, const BonusKey& key, std::uint32_t heads, std::size_t raw_row_bytes,
                     std::vector<RowRequest> requests) {
        if (key.ord_count == 0U || heads == 0U || raw_row_bytes == 0U ||
            requests.size() != std::size_t{key.ord_count} * heads) {
            return;
        }
        if (bonus_valid_ && bonus_key_ == key) return;
        cancel_bonus(&reader);
        bonus_key_ = key;
        bonus_heads_ = heads;
        bonus_raw_row_bytes_ = raw_row_bytes;
        bonus_requests_ = std::move(requests);
        bonus_bytes_.resize(bonus_requests_.size() * raw_row_bytes);
        bonus_ok_ = false;
        bonus_valid_ = true;
        bonus_active_ = worker_.start([this, &reader](StepWorker&) {
            reader.read_speculative(bonus_requests_, bonus_bytes_, bonus_requests_.size(), 0U);
            bonus_ok_ = true;
        });
    }

    // Joins any pending bonus job. If it succeeded and matches `key`, copies row 0 for each
    // ordinal into `ordinals[k].dst` and returns true (leaving row 0's speculative misses staged
    // in `reader` for commit_speculative). Otherwise returns false and discards unused bonus state
    // (and any stale staged misses when `reader != nullptr`).
    bool consume_bonus(const BonusKey& key, std::span<const OrdinalTarget> ordinals, std::size_t heads_bytes,
                       RowReader* reader = nullptr) noexcept {
        if (!bonus_valid_) return false;
        bonus_active_ = {};  // joins noexcept; swallows any speculative bonus error
        const bool matched = bonus_ok_ && bonus_key_ == key && ordinals.size() == key.ord_count &&
                             bonus_bytes_.size() == std::size_t{key.ord_count} * heads_bytes;
        bonus_valid_ = false;
        bonus_ok_ = false;
        if (!matched) {
            if (reader != nullptr) {
                try {
                    reader->discard_speculative();
                } catch (...) {}
            }
            return false;
        }
        for (std::size_t k = 0; k < ordinals.size(); ++k) {
            if (ordinals[k].dst == nullptr) {
                if (reader != nullptr) {
                    try {
                        reader->discard_speculative();
                    } catch (...) {}
                }
                return false;
            }
            std::memcpy(ordinals[k].dst, bonus_bytes_.data() + k * heads_bytes, heads_bytes);
        }
        return true;
    }

    // Joins and clears any pending bonus prefetch; optionally discards its staged speculative misses.
    void cancel_bonus(RowReader* reader = nullptr) noexcept {
        if (!bonus_valid_) return;
        bonus_active_ = {};
        bonus_valid_ = false;
        bonus_ok_ = false;
        if (reader != nullptr) {
            try {
                reader->discard_speculative();
            } catch (...) {}
        }
    }

    // Stops any in-flight job and joins the persistent worker thread before reader/buffers are freed.
    void stop() noexcept {
        cancel_bonus();
        worker_.stop();
    }

    [[nodiscard]] bool worker_started() const noexcept { return worker_.started(); }
    [[nodiscard]] std::uint64_t sequence() const noexcept { return seq_; }
    [[nodiscard]] bool bonus_pending() const noexcept { return bonus_valid_; }

private:
    static bool row_is_active(const StepPlan& plan, std::uint32_t r) noexcept {
        return plan.row_active.empty() || plan.row_active[r] != 0U;
    }

    void execute_plan(StepWorker& w, const std::function<void(std::uint64_t)>& publish,
                      std::uint64_t seq1, std::uint64_t seq2) {
        const auto& p = plan_;
        const std::size_t heads_bytes = std::size_t{p.heads} * p.raw_row_bytes;
        const std::uint32_t span_rows = p.rows - p.row_begin;
        const std::size_t rem_ords = p.ordinals.size() > 1U ? p.ordinals.size() - 1U : 0U;
        bool stage1_done = false;
        try {
            // ---- Stage 1: first local ordinal ----
            if (!p.stage1_requests.empty()) {
                const auto& o0 = p.ordinals.front();
                if (!p.has_inactive_row) {
                    const std::size_t need = std::size_t{span_rows} * heads_bytes;
                    if (o0.row_stride_bytes == heads_bytes || span_rows == 1U) {
                        std::span<std::uint8_t> dst(o0.dst + std::size_t{p.row_begin} * o0.row_stride_bytes, need);
                        if (p.speculative) p.reader->read_speculative(p.stage1_requests, dst, p.heads, p.row_begin);
                        else p.reader->read(p.stage1_requests, dst);
                    } else {
                        scratch_.resize(need);
                        if (p.speculative) p.reader->read_speculative(p.stage1_requests, scratch_, p.heads, p.row_begin);
                        else p.reader->read(p.stage1_requests, scratch_);
                        for (std::uint32_t i = 0; i < span_rows; ++i) {
                            std::memcpy(o0.dst + std::size_t{p.row_begin + i} * o0.row_stride_bytes,
                                        scratch_.data() + std::size_t{i} * heads_bytes, heads_bytes);
                        }
                    }
                } else {
                    std::size_t off = 0;
                    for (std::uint32_t r = p.row_begin; r < p.rows; ++r) {
                        if (!row_is_active(p, r)) continue;
                        const auto req = std::span<const RowRequest>(p.stage1_requests).subspan(off, p.heads);
                        const std::span<std::uint8_t> dst(o0.dst + std::size_t{r} * o0.row_stride_bytes, heads_bytes);
                        if (p.speculative) p.reader->read_speculative(req, dst, p.heads, r);
                        else p.reader->read(req, dst);
                        off += p.heads;
                    }
                }
            }
            stage1_done = true;
            if (publish) publish(seq1);
            w.signal_stage(1U);

            // ---- Stage 2: all remaining local ordinals in one multi-shard batch ----
            if (rem_ords != 0U && !p.stage2_requests.empty()) {
                const std::size_t row_rem_reqs = rem_ords * p.heads;
                const std::size_t row_rem_bytes = rem_ords * heads_bytes;
                if (!p.has_inactive_row) {
                    const std::size_t need = std::size_t{span_rows} * row_rem_bytes;
                    bool contiguous_direct = (span_rows == 1U);
                    if (contiguous_direct) {
                        const std::uint8_t* const base =
                            p.ordinals[1].dst + std::size_t{p.row_begin} * p.ordinals[1].row_stride_bytes;
                        for (std::size_t k = 1U; k < rem_ords; ++k) {
                            const std::uint8_t* const cur =
                                p.ordinals[1U + k].dst + std::size_t{p.row_begin} * p.ordinals[1U + k].row_stride_bytes;
                            if (cur != base + k * heads_bytes) {
                                contiguous_direct = false;
                                break;
                            }
                        }
                    }
                    if (contiguous_direct) {
                        std::span<std::uint8_t> dst(
                            p.ordinals[1].dst + std::size_t{p.row_begin} * p.ordinals[1].row_stride_bytes, need);
                        if (p.speculative) p.reader->read_speculative(p.stage2_requests, dst, row_rem_reqs, p.row_begin);
                        else p.reader->read(p.stage2_requests, dst);
                    } else {
                        scratch_.resize(need);
                        if (p.speculative) p.reader->read_speculative(p.stage2_requests, scratch_, row_rem_reqs, p.row_begin);
                        else p.reader->read(p.stage2_requests, scratch_);
                        for (std::uint32_t i = 0; i < span_rows; ++i) {
                            const std::uint32_t r = p.row_begin + i;
                            for (std::size_t k = 0; k < rem_ords; ++k) {
                                const auto& ok = p.ordinals[1U + k];
                                std::memcpy(ok.dst + std::size_t{r} * ok.row_stride_bytes,
                                            scratch_.data() + (std::size_t{i} * rem_ords + k) * heads_bytes,
                                            heads_bytes);
                            }
                        }
                    }
                } else {
                    scratch_.resize(row_rem_bytes);
                    std::size_t off = 0;
                    for (std::uint32_t r = p.row_begin; r < p.rows; ++r) {
                        if (!row_is_active(p, r)) continue;
                        const auto req = std::span<const RowRequest>(p.stage2_requests).subspan(off, row_rem_reqs);
                        if (p.speculative) p.reader->read_speculative(req, scratch_, row_rem_reqs, r);
                        else p.reader->read(req, scratch_);
                        for (std::size_t k = 0; k < rem_ords; ++k) {
                            const auto& ok = p.ordinals[1U + k];
                            std::memcpy(ok.dst + std::size_t{r} * ok.row_stride_bytes,
                                        scratch_.data() + k * heads_bytes, heads_bytes);
                        }
                        off += row_rem_reqs;
                    }
                }
            }
            if (publish) publish(seq2);
            w.signal_stage(2U);
        } catch (...) {
            const std::size_t start_ord = stage1_done ? 1U : 0U;
            for (std::size_t oi = start_ord; oi < p.ordinals.size(); ++oi) {
                const auto& o = p.ordinals[oi];
                if (o.dst == nullptr) continue;
                for (std::uint32_t r = p.row_begin; r < p.rows; ++r) {
                    if (row_is_active(p, r)) {
                        std::memset(o.dst + std::size_t{r} * o.row_stride_bytes, 0, heads_bytes);
                    }
                }
            }
            if (publish) publish(seq2);
            w.signal_stage(2U);
            throw;
        }
    }

    StepWorker worker_;
    StepPlan plan_;
    std::vector<std::uint8_t> scratch_;
    std::uint64_t seq_ = 0;

    BonusKey bonus_key_{};
    std::uint32_t bonus_heads_ = 0;
    std::size_t bonus_raw_row_bytes_ = 0;
    std::vector<RowRequest> bonus_requests_;
    std::vector<std::uint8_t> bonus_bytes_;
    bool bonus_valid_ = false;
    bool bonus_ok_ = false;
    StepWorker::Active bonus_active_;
};

}  // namespace strix::engram
