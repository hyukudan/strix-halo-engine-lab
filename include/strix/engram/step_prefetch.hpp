#pragma once

// Token-time multi-ordinal asynchronous Engram prefetch over RowReader + AsyncPrefetcher.
//
// Schedules a step's or verify window's local Engram layers in two FIFO stages on one persistent
// background thread (AsyncPrefetcher):
//   Stage 1: first local Engram ordinal (e.g. Hy4 layer 1 / ordinal 0), published immediately
//            so layer 1 wakes as soon as its shard finishes while layer 0 runs on the GPU.
//   Stage 2: remaining local ordinals (e.g. Hy4 layers 11/21/31 / ordinals 1..3) submitted in
//            one combined RowReader batch so multi-shard io_uring fetches all shards concurrently
//            while layers 1..10 run on the GPU, then scattered into each ordinal's pinned slot.
//
// Also supports optional single-token bonus-anchor prefetch (started before neural drafting such
// as MTP/DFly2 and consumed by the next step or verify pass when (pos, ngram_tail) matches;
// uses read_speculative + AsyncPrefetcher::cancel_speculative so unused prefetches never pollute
// PayloadCache and unstarted bonus reads are dropped before touching NVMe).
//
// Watermarks published via the caller's Publish callback (e.g. HipHostReady::publish) are
// strictly monotonically increasing and are ALWAYS published to the job's final watermark even
// when RowReader throws or Scope unwinds (cancelling unstarted Stage 2 via IdleGuard and zeroing
// unwritten slices), so device stream waits never deadlock.
//
// Vendor-free, host-only.

#include "strix/engram/async_prefetcher.hpp"
#include "strix/engram/row_reader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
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
    // On early exit / exception unwind, destructor cancels any unstarted Stage 2 read and drains
    // in-flight reads via AsyncPrefetcher::IdleGuard, publishes the final watermark (after zeroing
    // unwritten slices) so stream waits cannot hang, then runs optional on_unwind (e.g. stream sync).
    class Scope {
    public:
        Scope() = default;
        Scope(StepPrefetch* owner, AsyncPrefetcher::IdleGuard guard, std::uint32_t first_ordinal,
              std::uint32_t stage1_layer_key, std::uint64_t stage1_seq, std::uint64_t stage2_seq,
              bool has_stage2, std::function<void()> on_unwind = {}) noexcept
            : owner_(owner),
              guard_(std::move(guard)),
              first_ordinal_(first_ordinal),
              stage1_layer_key_(stage1_layer_key),
              stage1_seq_(stage1_seq),
              stage2_seq_(stage2_seq),
              has_stage2_(has_stage2),
              on_unwind_(std::move(on_unwind)) {}

        Scope(Scope&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)),
              guard_(std::move(other.guard_)),
              first_ordinal_(other.first_ordinal_),
              stage1_layer_key_(other.stage1_layer_key_),
              stage1_seq_(std::exchange(other.stage1_seq_, 0U)),
              stage2_seq_(std::exchange(other.stage2_seq_, 0U)),
              has_stage2_(other.has_stage2_),
              on_unwind_(std::move(other.on_unwind_)) {}

        Scope& operator=(Scope&& other) noexcept {
            if (this != &other) {
                unwind_noexcept();
                owner_ = std::exchange(other.owner_, nullptr);
                guard_ = std::move(other.guard_);
                first_ordinal_ = other.first_ordinal_;
                stage1_layer_key_ = other.stage1_layer_key_;
                stage1_seq_ = std::exchange(other.stage1_seq_, 0U);
                stage2_seq_ = std::exchange(other.stage2_seq_, 0U);
                has_stage2_ = other.has_stage2_;
                on_unwind_ = std::move(other.on_unwind_);
            }
            return *this;
        }

        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

        ~Scope() { unwind_noexcept(); }

        [[nodiscard]] bool active() const noexcept { return owner_ != nullptr; }

        // Watermark required before reading `ordinal`'s pinned host slice (0 if no async job is active).
        [[nodiscard]] std::uint64_t wait_seq(std::uint32_t ordinal) const noexcept {
            if (owner_ == nullptr) return 0U;
            return ordinal == first_ordinal_ ? stage1_seq_ : stage2_seq_;
        }

        // Host-side per-ordinal readiness wait via AsyncPrefetcher::wait_for_layer (rethrows stage error).
        AsyncPrefetcher::WaitStatus wait_for_ordinal(std::uint32_t ordinal) {
            if (owner_ == nullptr || !owner_->prefetcher_) return AsyncPrefetcher::WaitStatus::none;
            if (ordinal == first_ordinal_ || !has_stage2_) {
                return owner_->prefetcher_->wait_for_layer(stage1_layer_key_);
            }
            return owner_->prefetcher_->wait_for_layer(kStage2LayerKey);
        }

        // Non-blocking readiness check for `ordinal`'s stage.
        [[nodiscard]] bool is_ordinal_ready(std::uint32_t ordinal) const noexcept {
            if (owner_ == nullptr || !owner_->prefetcher_) return true;
            if (ordinal == first_ordinal_ || !has_stage2_) {
                return owner_->prefetcher_->is_layer_ready(stage1_layer_key_);
            }
            return owner_->prefetcher_->is_layer_ready(kStage2LayerKey);
        }

        // Waits for all stages of the job to complete and rethrows any RowReader exception.
        void finish() {
            on_unwind_ = {};
            guard_.dismiss();
            StepPrefetch* const owner = std::exchange(owner_, nullptr);
            if (owner == nullptr) return;
            struct ActiveReset {
                StepPrefetch* o;
                ~ActiveReset() noexcept { o->job_active_ = false; }
            } reset{owner};
            if (owner->prefetcher_) {
                owner->prefetcher_->wait_idle();
            }
        }

    private:
        void unwind_noexcept() noexcept {
            StepPrefetch* const owner = std::exchange(owner_, nullptr);
            if (owner == nullptr) {
                guard_.dismiss();
                on_unwind_ = {};
                return;
            }
            // Release IdleGuard(cancel_pending=true) first: cancels unstarted Stage 2 and drains any
            // in-flight Stage 1/Stage 2 read before touching pinned slices or running stream sync.
            guard_ = AsyncPrefetcher::IdleGuard{};
            if (!owner->job_state_.final_published.load(std::memory_order_acquire)) {
                const std::size_t start_ord =
                    owner->job_state_.stage1_done.load(std::memory_order_acquire) ? 1U : 0U;
                owner->zero_unwritten_slices(start_ord);
                if (owner->job_state_.publish) {
                    try {
                        owner->job_state_.publish(stage2_seq_);
                    } catch (...) {}
                }
                owner->job_state_.final_published.store(true, std::memory_order_release);
            }
            owner->job_active_ = false;
            if (on_unwind_) {
                try {
                    on_unwind_();
                } catch (...) {}
            }
            on_unwind_ = {};
        }

        StepPrefetch* owner_ = nullptr;
        AsyncPrefetcher::IdleGuard guard_{};
        std::uint32_t first_ordinal_ = 0;
        std::uint32_t stage1_layer_key_ = 0;
        std::uint64_t stage1_seq_ = 0;
        std::uint64_t stage2_seq_ = 0;
        bool has_stage2_ = false;
        std::function<void()> on_unwind_;
    };

    StepPrefetch() = default;
    ~StepPrefetch() { stop(); }
    StepPrefetch(const StepPrefetch&) = delete;
    StepPrefetch& operator=(const StepPrefetch&) = delete;

    // Starts a 2-stage async read for `plan` on the persistent AsyncPrefetcher.
    // Cancels any pending bonus job before starting. Returns an inactive Scope if no rows need reading.
    [[nodiscard]] Scope start(StepPlan plan, std::function<void(std::uint64_t)> publish,
                              std::function<void()> on_unwind = {}) {
        if (job_active_) {
            throw std::logic_error("engram StepPrefetch: a step job is already active");
        }
        cancel_bonus(bonus_reader_);
        if (plan.ordinals.empty() || plan.row_begin >= plan.rows) return {};
        if (!plan.reader || plan.heads == 0U || plan.raw_row_bytes == 0U)
            throw std::invalid_argument("engram StepPrefetch: invalid plan");
        if (plan.reader->row_bytes() != plan.raw_row_bytes)
            throw std::invalid_argument("engram StepPrefetch: raw_row_bytes disagrees with RowReader");
        if (plan.stage1_requests.empty() && plan.stage2_requests.empty()) return {};
        const std::size_t rem_ords = plan.ordinals.size() > 1U ? plan.ordinals.size() - 1U : 0U;
        std::vector<std::uint32_t> active_rows_buf;
        if (!plan.has_inactive_row) {
            const std::size_t active_rows = plan.rows - plan.row_begin;
            if (plan.stage1_requests.size() != active_rows * plan.heads)
                throw std::invalid_argument("engram StepPrefetch: stage1 request count mismatch");
            if (plan.stage2_requests.size() != active_rows * rem_ords * plan.heads)
                throw std::invalid_argument("engram StepPrefetch: stage2 request count mismatch");
        } else {
            if (!plan.row_active.empty() && plan.row_active.size() != plan.rows)
                throw std::invalid_argument("engram StepPrefetch: row_active size mismatch");
            active_rows_buf.reserve(plan.rows - plan.row_begin);
            for (std::uint32_t r = plan.row_begin; r < plan.rows; ++r)
                if (row_is_active(plan, r)) active_rows_buf.push_back(r);
            const std::size_t active_rows = active_rows_buf.size();
            if (plan.stage1_requests.size() != active_rows * plan.heads)
                throw std::invalid_argument("engram StepPrefetch: masked stage1 request count mismatch");
            if (plan.stage2_requests.size() != active_rows * rem_ords * plan.heads)
                throw std::invalid_argument("engram StepPrefetch: masked stage2 request count mismatch");
        }

        ensure_prefetcher();
        const std::uint64_t seq1 = ++seq_;
        const std::uint64_t seq2 = ++seq_;
        const std::uint32_t first_ord = plan.ordinals.front().ordinal;
        const std::uint32_t stage1_key = first_ord < kStage1FallbackKey ? first_ord : kStage1FallbackKey;
        const bool has_stage2 = (rem_ords != 0U && !plan.stage2_requests.empty());
        const std::uint32_t span_rows = plan.rows - plan.row_begin;

        plan_ = std::move(plan);
        active_row_indices_ = std::move(active_rows_buf);
        job_state_.reset(std::move(publish), seq1, seq2);
        job_active_ = true;

        AsyncPrefetcher::IdleGuard guard(&*prefetcher_, /*cancel_pending=*/true);
        try {
            const PrefetchKey key1{
                .layer = stage1_key,
                .pos0 = plan_.row_begin,
                .rows = span_rows,
                .speculative = plan_.speculative,
                .tag = seq1,
            };
            (void)prefetcher_->prefetch(key1, [this, has_stage2](const PrefetchKey&) {
                execute_stage1(has_stage2);
            });
            if (has_stage2) {
                const PrefetchKey key2{
                    .layer = kStage2LayerKey,
                    .pos0 = plan_.row_begin,
                    .rows = span_rows,
                    .speculative = plan_.speculative,
                    .tag = seq2,
                };
                (void)prefetcher_->prefetch(key2, [this](const PrefetchKey&) {
                    execute_stage2();
                });
            }
        } catch (...) {
            guard = AsyncPrefetcher::IdleGuard{};
            job_active_ = false;
            throw;
        }
        return Scope(this, std::move(guard), first_ord, stage1_key, seq1, seq2, has_stage2, std::move(on_unwind));
    }

    // Starts a single-token speculative bonus-anchor prefetch across all local ordinals.
    // `requests` must contain `key.ord_count * heads` requests in [ord_idx][head] order.
    // Refuses cleanly (returning false) if a step/verify job is already active so it can never
    // cancel or orphan Stage 2 of an active verify job.
    bool start_bonus(RowReader& reader, const BonusKey& key, std::uint32_t heads, std::size_t raw_row_bytes,
                     std::vector<RowRequest> requests) {
        if (job_active_) return false;
        if (key.ord_count == 0U || heads == 0U || raw_row_bytes == 0U ||
            requests.size() != std::size_t{key.ord_count} * heads) {
            return false;
        }
        if (bonus_valid_ && bonus_key_ == key && bonus_reader_ == &reader) return true;
        cancel_bonus(bonus_reader_);
        ensure_prefetcher();
        bonus_key_ = key;
        bonus_heads_ = heads;
        bonus_raw_row_bytes_ = raw_row_bytes;
        bonus_requests_ = std::move(requests);
        bonus_bytes_.resize(bonus_requests_.size() * raw_row_bytes);
        bonus_reader_ = &reader;
        bonus_ok_ = false;
        bonus_valid_ = true;
        const PrefetchKey pkey{
            .layer = kBonusLayerKey,
            .pos0 = key.position,
            .rows = 1U,
            .speculative = true,
            .tag = ++bonus_seq_,
        };
        try {
            (void)prefetcher_->prefetch(pkey, [this, &reader](const PrefetchKey&) {
                reader.read_speculative(bonus_requests_, bonus_bytes_, bonus_requests_.size(), 0U);
                bonus_ok_ = true;
            });
        } catch (...) {
            bonus_valid_ = false;
            bonus_ok_ = false;
            bonus_reader_ = nullptr;
            throw;
        }
        return true;
    }

    // Joins any pending bonus job. If it succeeded and matches `key` (and `reader == nullptr || reader == bonus_reader_`),
    // copies row 0 for each ordinal into `ordinals[k].dst` and returns true (leaving row 0's speculative misses staged
    // in `bonus_reader_` for commit_speculative). If `reader != nullptr && reader != bonus_reader_`, returns false
    // without touching either reader. Otherwise returns false and discards unused bonus state on `bonus_reader_`.
    bool consume_bonus(const BonusKey& key, std::span<const OrdinalTarget> ordinals, std::size_t heads_bytes,
                       RowReader* reader = nullptr) noexcept {
        if (!bonus_valid_) return false;
        if (reader != nullptr && reader != bonus_reader_) return false;
        RowReader* const target = bonus_reader_;
        if (prefetcher_) {
            try {
                if (prefetcher_->wait_for_layer(kBonusLayerKey) != AsyncPrefetcher::WaitStatus::completed) {
                    bonus_ok_ = false;
                }
            } catch (...) {
                bonus_ok_ = false;
            }
        }
        const bool matched = bonus_ok_ && bonus_key_ == key && ordinals.size() == key.ord_count &&
                             bonus_bytes_.size() == std::size_t{key.ord_count} * heads_bytes;
        bonus_valid_ = false;
        bonus_ok_ = false;
        bonus_reader_ = nullptr;
        if (!matched) {
            if (target != nullptr) {
                try {
                    target->discard_speculative();
                } catch (...) {}
            }
            return false;
        }
        for (std::size_t k = 0; k < ordinals.size(); ++k) {
            if (ordinals[k].dst == nullptr) {
                if (target != nullptr) {
                    try {
                        target->discard_speculative();
                    } catch (...) {}
                }
                return false;
            }
            std::memcpy(ordinals[k].dst, bonus_bytes_.data() + k * heads_bytes, heads_bytes);
        }
        return true;
    }

    // Cancels and drains any pending speculative bonus prefetch and discards its staged misses.
    // When `reader != nullptr`, only cancels/discards if `reader == bonus_reader_` so another reader
    // cannot discard the wrong `bonus_reader_`.
    void cancel_bonus(RowReader* reader = nullptr) noexcept {
        if (!bonus_valid_) {
            if (reader == nullptr || reader == bonus_reader_) {
                bonus_reader_ = nullptr;
            }
            return;
        }
        if (reader != nullptr && reader != bonus_reader_) return;
        if (job_active_) return;
        RowReader* const target = bonus_reader_;
        if (prefetcher_) {
            (void)prefetcher_->cancel_speculative(true);
        }
        bonus_valid_ = false;
        bonus_ok_ = false;
        bonus_reader_ = nullptr;
        if (target != nullptr) {
            try {
                target->discard_speculative();
            } catch (...) {}
        }
    }

    // Stops any in-flight job and joins the persistent worker thread before reader/buffers are freed.
    void stop() noexcept {
        cancel_bonus(bonus_reader_);
        if (prefetcher_) {
            prefetcher_->stop();
            prefetcher_.reset();
        }
        job_active_ = false;
    }

    [[nodiscard]] bool worker_started() const noexcept { return prefetcher_ && prefetcher_->started(); }
    [[nodiscard]] std::uint64_t sequence() const noexcept { return seq_; }
    [[nodiscard]] bool bonus_pending() const noexcept { return bonus_valid_; }
    [[nodiscard]] AsyncPrefetcherStats prefetcher_stats() const noexcept {
        return prefetcher_ ? prefetcher_->stats() : AsyncPrefetcherStats{};
    }

private:
    static constexpr std::uint32_t kStage1FallbackKey = 0xFFFFFFFDU;
    static constexpr std::uint32_t kStage2LayerKey = 0xFFFFFFFEU;
    static constexpr std::uint32_t kBonusLayerKey = 0xFFFFFFFFU;

    struct JobState {
        std::function<void(std::uint64_t)> publish;
        std::uint64_t seq1 = 0U;
        std::uint64_t seq2 = 0U;
        std::atomic<bool> stage1_done{false};
        std::atomic<bool> stage1_failed{false};
        std::atomic<bool> final_published{false};

        void reset(std::function<void(std::uint64_t)> pub, std::uint64_t s1, std::uint64_t s2) noexcept {
            publish = std::move(pub);
            seq1 = s1;
            seq2 = s2;
            stage1_done.store(false, std::memory_order_relaxed);
            stage1_failed.store(false, std::memory_order_relaxed);
            final_published.store(false, std::memory_order_relaxed);
        }
    };

    void ensure_prefetcher() {
        if (!prefetcher_) {
            prefetcher_.emplace(AsyncPrefetcher::kDefaultQueueDepth);
        }
    }

    static bool row_is_active(const StepPlan& plan, std::uint32_t r) noexcept {
        return plan.row_active.empty() || plan.row_active[r] != 0U;
    }

    void zero_unwritten_slices(std::size_t start_ord) noexcept {
        const auto& p = plan_;
        const std::size_t heads_bytes = std::size_t{p.heads} * p.raw_row_bytes;
        for (std::size_t oi = start_ord; oi < p.ordinals.size(); ++oi) {
            const auto& o = p.ordinals[oi];
            if (o.dst == nullptr) continue;
            for (std::uint32_t r = p.row_begin; r < p.rows; ++r) {
                if (row_is_active(p, r)) {
                    std::memset(o.dst + std::size_t{r} * o.row_stride_bytes, 0, heads_bytes);
                }
            }
        }
    }

    void execute_stage1(bool has_stage2) {
        const auto& p = plan_;
        const std::size_t heads_bytes = std::size_t{p.heads} * p.raw_row_bytes;
        const std::uint32_t span_rows = p.rows - p.row_begin;
        try {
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
                } else if (!active_row_indices_.empty()) {
                    const std::size_t n_act = active_row_indices_.size();
                    const std::size_t need = n_act * heads_bytes;
                    const bool contig =
                        (n_act == 1U) || (active_row_indices_.back() - active_row_indices_.front() + 1U == n_act);
                    if (contig && (o0.row_stride_bytes == heads_bytes || n_act == 1U)) {
                        const std::uint32_t r0 = active_row_indices_.front();
                        std::span<std::uint8_t> dst(o0.dst + std::size_t{r0} * o0.row_stride_bytes, need);
                        if (p.speculative) p.reader->read_speculative(p.stage1_requests, dst, p.heads, r0);
                        else p.reader->read(p.stage1_requests, dst);
                    } else {
                        scratch_.resize(need);
                        if (p.speculative) {
                            p.reader->read_speculative(p.stage1_requests, scratch_, p.heads,
                                                       std::span<const std::uint32_t>(active_row_indices_));
                        } else {
                            p.reader->read(p.stage1_requests, scratch_);
                        }
                        for (std::size_t i = 0U; i < n_act; ++i) {
                            const std::uint32_t r = active_row_indices_[i];
                            std::memcpy(o0.dst + std::size_t{r} * o0.row_stride_bytes,
                                        scratch_.data() + i * heads_bytes, heads_bytes);
                        }
                    }
                }
            }
            job_state_.stage1_done.store(true, std::memory_order_release);
            if (job_state_.publish) job_state_.publish(job_state_.seq1);
            if (!has_stage2) {
                if (job_state_.publish) job_state_.publish(job_state_.seq2);
                job_state_.final_published.store(true, std::memory_order_release);
            }
        } catch (...) {
            job_state_.stage1_failed.store(true, std::memory_order_release);
            const std::size_t start_ord =
                job_state_.stage1_done.load(std::memory_order_acquire) ? 1U : 0U;
            zero_unwritten_slices(start_ord);
            if (job_state_.publish) {
                try {
                    job_state_.publish(job_state_.seq2);
                } catch (...) {}
            }
            job_state_.final_published.store(true, std::memory_order_release);
            throw;
        }
    }

    void execute_stage2() {
        if (job_state_.stage1_failed.load(std::memory_order_acquire)) return;
        const auto& p = plan_;
        const std::size_t heads_bytes = std::size_t{p.heads} * p.raw_row_bytes;
        const std::uint32_t span_rows = p.rows - p.row_begin;
        const std::size_t rem_ords = p.ordinals.size() > 1U ? p.ordinals.size() - 1U : 0U;
        try {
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
                } else if (!active_row_indices_.empty()) {
                    const std::size_t n_act = active_row_indices_.size();
                    const std::size_t need = n_act * row_rem_bytes;
                    bool contiguous_direct = (n_act == 1U);
                    if (contiguous_direct) {
                        const std::uint32_t r0 = active_row_indices_.front();
                        const std::uint8_t* const base =
                            p.ordinals[1].dst + std::size_t{r0} * p.ordinals[1].row_stride_bytes;
                        for (std::size_t k = 1U; k < rem_ords; ++k) {
                            const std::uint8_t* const cur =
                                p.ordinals[1U + k].dst + std::size_t{r0} * p.ordinals[1U + k].row_stride_bytes;
                            if (cur != base + k * heads_bytes) {
                                contiguous_direct = false;
                                break;
                            }
                        }
                    }
                    if (contiguous_direct) {
                        const std::uint32_t r0 = active_row_indices_.front();
                        std::span<std::uint8_t> dst(
                            p.ordinals[1].dst + std::size_t{r0} * p.ordinals[1].row_stride_bytes, need);
                        if (p.speculative) p.reader->read_speculative(p.stage2_requests, dst, row_rem_reqs, r0);
                        else p.reader->read(p.stage2_requests, dst);
                    } else {
                        scratch_.resize(need);
                        if (p.speculative) {
                            p.reader->read_speculative(p.stage2_requests, scratch_, row_rem_reqs,
                                                       std::span<const std::uint32_t>(active_row_indices_));
                        } else {
                            p.reader->read(p.stage2_requests, scratch_);
                        }
                        for (std::size_t i = 0U; i < n_act; ++i) {
                            const std::uint32_t r = active_row_indices_[i];
                            for (std::size_t k = 0; k < rem_ords; ++k) {
                                const auto& ok = p.ordinals[1U + k];
                                std::memcpy(ok.dst + std::size_t{r} * ok.row_stride_bytes,
                                            scratch_.data() + (i * rem_ords + k) * heads_bytes, heads_bytes);
                            }
                        }
                    }
                }
            }
            if (job_state_.publish) job_state_.publish(job_state_.seq2);
            job_state_.final_published.store(true, std::memory_order_release);
        } catch (...) {
            zero_unwritten_slices(1U);
            if (job_state_.publish) {
                try {
                    job_state_.publish(job_state_.seq2);
                } catch (...) {}
            }
            job_state_.final_published.store(true, std::memory_order_release);
            throw;
        }
    }

    std::optional<AsyncPrefetcher> prefetcher_;
    StepPlan plan_;
    std::vector<std::uint32_t> active_row_indices_;
    JobState job_state_;
    std::vector<std::uint8_t> scratch_;
    std::uint64_t seq_ = 0;
    std::uint64_t bonus_seq_ = 0;
    bool job_active_ = false;

    BonusKey bonus_key_{};
    std::uint32_t bonus_heads_ = 0;
    std::size_t bonus_raw_row_bytes_ = 0;
    std::vector<RowRequest> bonus_requests_;
    std::vector<std::uint8_t> bonus_bytes_;
    RowReader* bonus_reader_ = nullptr;
    bool bonus_valid_ = false;
    bool bonus_ok_ = false;
};

}  // namespace strix::engram
