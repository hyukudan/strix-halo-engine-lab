#pragma once

#include "strix/model_contract.hpp"
#include "strix/ple_rolling.hpp"
#include "strix/ple_table.hpp"
#include "strix/ple_direct.hpp"
#include "strix/model_manifest.hpp"
#include "strix/model_runtime_binding.hpp"
#include "strix/execution_tensor_access.hpp"
#include "strix/session_state_memory.hpp"
#include "strix/sparse_lookup_executor.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <future>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix {

class MappedModelFile;

// One bounded O_DIRECT cache per immutable PLE table, shared by every resident slot.
class PagedPleSource {
public:
    PagedPleSource(std::shared_ptr<const MappedModelFile>, const ManifestTensor&, const RuntimeTensorBinding&,
        unsigned inflight_ios);
    ~PagedPleSource();
    PagedPleSource(const PagedPleSource&) = delete;
    PagedPleSource& operator=(const PagedPleSource&) = delete;
    void source(std::uintptr_t table, std::uint64_t generation, std::span<const std::uint64_t> rows,
        const std::function<void()>& copy);
    void read_row(std::uint64_t row, std::span<std::byte> destination) const;
    void warm(std::span<const std::uint64_t> rows) noexcept;
    [[nodiscard]] const char* reader() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct PleHistoryHashContract {
    static constexpr std::size_t maximum_heads = 32;
    static constexpr std::size_t maximum_ngram = 8;

    std::uint32_t ngram_size = 0;
    std::uint32_t heads_per_ngram = 0;
    std::uint32_t head_count = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t eos_token_id = 0;
    std::uint64_t row_bytes = 0;
    std::array<std::uint64_t, maximum_ngram> multipliers{};
    std::array<std::uint64_t, maximum_heads> head_offsets{};
    std::array<std::uint64_t, maximum_heads> head_vocab_sizes{};
    std::uint64_t minimum_table_rows = 0;
};

[[nodiscard]] inline std::uint64_t ple_window_staging_stride(const ModelContract& model, bool paged) noexcept {
    // Both projection row paths require 16-byte alignment.
    return paged ? ((model.ple_embed_dim * model.bytes_bf16 + 15U) & ~UINT64_C(15))
                 : PleHistoryHashContract::maximum_heads * 512ULL;
}

[[nodiscard]] PleHistoryHashContract build_ple_history_hash_contract(
    const ModelContract& model);

struct PleHistoryHashResult {
    std::array<std::uint64_t, PleHistoryHashContract::maximum_heads> row_ids{};
    std::uint32_t row_count = 0;
    std::array<std::uint32_t, PleHistoryHashContract::maximum_ngram - 1> next_context{};
    std::uint32_t context_count = 0;
};

[[nodiscard]] PleHistoryHashResult hash_ple_token(
    const PleHistoryHashContract& contract,
    std::uint32_t token_id,
    std::span<const std::uint32_t> previous_context);

void hash_ple_tokens(const PleHistoryHashContract& contract, std::span<const std::uint32_t> tokens,
    std::span<const std::uint32_t> previous, std::span<PleHistoryHashResult> out);

using PleEmbeddingLookupHandle = std::uint64_t;

struct PleEmbeddingLookupRequest {
    std::span<const std::uint64_t> row_ids;
    std::uint64_t row_bytes = 0;
    const ManifestTensor* table_manifest = nullptr;
    const RuntimeTensorBinding* table_runtime = nullptr;
};

class PleEmbeddingLookupBackend {
public:
    virtual ~PleEmbeddingLookupBackend() = default;

    [[nodiscard]] virtual std::uint64_t implementation_identity() const noexcept = 0;

    [[nodiscard]] virtual PleEmbeddingLookupHandle start(
        const PleEmbeddingLookupRequest& request) = 0;

    virtual void finish(
        PleEmbeddingLookupHandle handle,
        std::span<std::byte> destination) = 0;

    virtual void cancel(
        PleEmbeddingLookupHandle handle) noexcept = 0;
};

class FileMappedPleEmbeddingLookupBackend final
    : public PleEmbeddingLookupBackend {
public:
    FileMappedPleEmbeddingLookupBackend();   // out of line: the helper type is complete only in ple_embedding_lookup.cpp
    // Prompt staging already spreads independent token rows across workers.
    explicit FileMappedPleEmbeddingLookupBackend(bool page_heads, unsigned inflight_ios = 0,
        std::shared_ptr<PagedPleSource> paged_source = {});
    // The mapping owner must outlive the backend or finish/cancel of its lookup.
    // Destruction drains workers before returning to that owner.
    ~FileMappedPleEmbeddingLookupBackend() override;
    // Exclusive helper ownership: a copy or move would share or orphan an in-flight pre-issue.
    FileMappedPleEmbeddingLookupBackend(const FileMappedPleEmbeddingLookupBackend&) = delete;
    FileMappedPleEmbeddingLookupBackend& operator=(const FileMappedPleEmbeddingLookupBackend&) = delete;
    FileMappedPleEmbeddingLookupBackend(FileMappedPleEmbeddingLookupBackend&&) = delete;
    FileMappedPleEmbeddingLookupBackend& operator=(FileMappedPleEmbeddingLookupBackend&&) = delete;
    void bind_residency(std::shared_ptr<ple_reclaim::ResidencyManager::Turn> turn) {
        if (pending_.active) throw std::logic_error("PLE binding requires cancelled/drained lookup");
        residency_ = std::move(turn);
    }
    [[nodiscard]] auto residency() const { return residency_; }
    [[nodiscard]] const auto& paged_source() const noexcept { return paged_source_; }
    [[nodiscard]] unsigned paged_inflight_ios() const noexcept { return inflight_ios_; }
    void bind_prompt_source(std::shared_ptr<const ple_reclaim::DirectPageCache::View> view,
        std::uintptr_t table, std::uint64_t offset) {
        if (pending_.active) throw std::logic_error("PLE prompt view requires an idle helper");
        prompt_view_ = std::move(view); prompt_table_ = table; prompt_offset_ = offset;
    }
    [[nodiscard]] std::uint64_t implementation_identity() const noexcept override;

    // STRIX_PLE_PREISSUE (default on where enable_preissue() admitted the route; =0, STRIX_QPF2K_DEFAULTS=0 or
    // STRIX_BASELINE=1 turn it off): after start(),
    // issue the reads of `rows` now on a parked helper through the same source the gather will use (bound
    // residency turn or active rolling source), with an empty copy. No bytes are handed over; the later
    // finish() finds the pages ready or joins them in flight. Joined at the end of finish(), in cancel() and
    // on destruction. Only O_DIRECT-owned sources; otherwise and on any error it does nothing.
    void preissue(std::span<const std::uint64_t> rows) noexcept;
    // Route gate (off by default): only the plain eager CLI decode turns it on, after its prompt is consumed and
    // never for an MTP session. Every other owner (MTP, serving, cohorts, distributed stages) keeps the plain path.
    void enable_preissue(bool on) noexcept { preissue_route_ = on; }
    [[nodiscard]] static bool preissue_enabled() noexcept;
    // Master switches first: STRIX_BASELINE=1 or STRIX_QPF2K_DEFAULTS=0 turn it off even with an explicit =1.
    [[nodiscard]] static bool preissue_enabled_from(const char* preissue, const char* defaults, const char* baseline) noexcept;

    [[nodiscard]] PleEmbeddingLookupHandle start(
        const PleEmbeddingLookupRequest& request) override;

    void finish(
        PleEmbeddingLookupHandle handle,
        std::span<std::byte> destination) override;

    void cancel(
        PleEmbeddingLookupHandle handle) noexcept override;

private:
    struct Pending {
        PleEmbeddingLookupHandle handle = 0;
        std::uintptr_t table_address = 0;
        std::uint64_t table_bytes = 0;
        std::uint64_t row_bytes = 0;
        std::uint64_t stored_row_bytes = 0;
        std::uint32_t ggml_type = 0;
        std::array<std::uint64_t, PleHistoryHashContract::maximum_heads> row_ids{};
        std::uint32_t row_count = 0;
        bool active = false;
        std::uint64_t mapping_generation = 0, residency_epoch = 0;
        std::uintptr_t rolling_source = 0;
        std::shared_ptr<ple_reclaim::ResidencyManager::Turn> residency;
    };

    struct PreissueWorker;
    struct PagedRead;
    void join_preissue() noexcept;

    PleEmbeddingLookupHandle next_handle_ = 1;
    Pending pending_;
    std::unique_ptr<PreissueWorker> preissue_;
    std::shared_ptr<PagedRead> paged_read_;
    std::shared_ptr<PagedPleSource> paged_source_;
    bool page_heads_ = false;
    unsigned inflight_ios_ = 0;
    bool preissue_route_ = false;
    std::shared_ptr<ple_reclaim::ResidencyManager::Turn> residency_;
    std::shared_ptr<const ple_reclaim::DirectPageCache::View> prompt_view_;
    std::uintptr_t prompt_table_ = 0;
    std::uint64_t prompt_offset_ = 0;
};

// One immutable file-mapped IQ4_NL window. Decode each distinct row once
// and scatter the decoded bytes in the original token/head order. A false
// result leaves destination untouched and selects ordinary gathering.
[[nodiscard]] bool gather_file_mapped_iq4_nl_unique(
    const PleEmbeddingLookupRequest&, std::size_t heads, std::size_t stride,
    std::span<std::byte> destination, std::size_t workers, std::uint64_t* major_faults = nullptr);

// The first occurrence of each ID owns a packed IQ4_NL row in its output
// slot. The final words of each staging row hold the anchor slot of each head.
[[nodiscard]] bool stage_file_mapped_iq4_nl_raw(
    const PleEmbeddingLookupRequest&, std::size_t heads, std::size_t stride, std::span<std::byte> destination);

struct PlannedPleEmbeddingLookupPolicy {
    std::uint64_t max_rows_per_io = 4;
    std::uint64_t max_inflight_ios = 4;
    // Zero preserves the legacy executor. Explicit 1..8 counts the outer
    // asynchronous lookup coordinator as a reader within this total budget.
    // Per backend/active lookup only; excludes threads internal to IoSource.
    std::uint32_t cpu_helper_threads = 0;
    // Explicit independent payload cache. Both zero preserve the legacy path.
    // Storage and tags are reserved once in the backend constructor, before
    // any lookup. Budget excludes existing async I/O operation payloads.
    std::uint64_t cache_capacity_rows = 0;
    std::uint64_t cache_byte_budget = 0;
    // Source bytes are immutable for this exact content identity throughout
    // the retained source owner's lifetime. Cache never crosses this binding.
    ModelContentIdentity cache_model_content{};
};

struct PlannedPleCacheStats {
    std::uint64_t hits = 0, misses = 0, inserted = 0, evicted = 0, invalidations = 0;
    std::uint64_t reserved_bytes = 0, resident_rows = 0;
    bool saturated = false;
};

class PlannedPleEmbeddingLookupBackend final
    : public PleEmbeddingLookupBackend {
public:
    // Source/config callers retain their owners until finish/cancel or backend
    // destruction has joined every submitted helper. No interruptible read
    // primitive exists: cancellation drains and discards, never releases early.
    // Single active lookup / externally serialized instance, including stats.
    // With caching enabled source_owner must retain this exact source and its
    // immutable model bytes. Cached payloads are raw BF16 rows, not decoded IQ4.
    explicit PlannedPleEmbeddingLookupBackend(
        SparseLookupIoSource& source,
        PlannedPleEmbeddingLookupPolicy policy = {},
        std::shared_ptr<const void> source_owner = {});

    [[nodiscard]] std::uint64_t implementation_identity() const noexcept override;
    [[nodiscard]] PlannedPleCacheStats cache_stats() const noexcept;
    [[nodiscard]] static std::uint64_t cache_reservation_bytes(PlannedPleEmbeddingLookupPolicy policy);

    [[nodiscard]] PleEmbeddingLookupHandle start(
        const PleEmbeddingLookupRequest& request) override;

    void finish(
        PleEmbeddingLookupHandle handle,
        std::span<std::byte> destination) override;

    void cancel(
        PleEmbeddingLookupHandle handle) noexcept override;

private:
    // The coordinator owns the plan until the last read completes. Transfer the
    // ranges with their payloads so publication needs no second copy of the plan.
    struct ReadResult {
        std::vector<SparseLookupIoOperation> io_plan;
        SparseLookupIoExecution execution;
    };
    struct Pending {
        PleEmbeddingLookupHandle handle = 0;
        std::uint64_t row_bytes = 0;
        std::array<std::uint64_t, PleHistoryHashContract::maximum_heads> row_ids{};
        std::uint32_t row_count = 0;
        std::future<ReadResult> future;
        std::array<std::size_t, PleHistoryHashContract::maximum_heads> cached_slots{};
        bool cache_enabled = false;
        bool active = false;
    };

    SparseLookupIoSource* source_ = nullptr;
    PlannedPleEmbeddingLookupPolicy policy_{};
    std::shared_ptr<const void> source_owner_;
    struct CacheSlot { std::uint64_t row = 0, age = 0; bool valid = false; };
    std::vector<CacheSlot> cache_slots_;
    std::vector<std::byte> cache_bytes_;
    std::uint64_t cache_row_bytes_ = 0, cache_rows_ = 0;
    const ManifestTensor* cache_manifest_ = nullptr;
    const RuntimeTensorBinding* cache_runtime_ = nullptr;
    RuntimeTensorBinding cache_binding_{};
    std::uint64_t cache_offset_ = 0, cache_table_bytes_ = 0, cache_table_rows_ = 0;
    PlannedPleCacheStats cache_counters_{};
    void cache_count(std::uint64_t& counter) noexcept;
    void cache_touch(std::size_t slot) noexcept;
    void cache_admit(const PleEmbeddingLookupRequest& request);
    void cache_insert(std::uint64_t row, const std::byte* bytes) noexcept;
    PleEmbeddingLookupHandle next_handle_ = 1;
    Pending pending_;
};

struct PleEmbeddingLookupSessionState {
    PleEmbeddingLookupHandle handle = 0;
    bool active = false;
    std::uint64_t sequence = 0;
    std::array<std::uint64_t, PleHistoryHashContract::maximum_heads> row_ids{};
    std::uint32_t row_count = 0;
};

struct PleEmbeddingLookupPrefetchState {
    PleEmbeddingLookupHandle handle = 0;
    std::uint64_t backend_identity = 0;
    std::uint32_t input_token_id = 0;
    std::uint64_t position = 0;
    std::uint64_t lookup_bytes = 0;
    PleHistoryHashResult hash;
    bool active = false;
};

[[nodiscard]] std::uint64_t ple_history_hash_contract_identity(
    const PleHistoryHashContract& contract) noexcept;

void start_ple_embedding_lookup_prefetch(
    const PleHistoryHashContract& contract,
    std::uint32_t ple_step_id,
    std::uint32_t input_token_id,
    std::uint64_t position,
    const ModelManifest& manifest,
    const ModelRuntimeBinding& weights,
    const ExecutionTensorAccessPlan& tensor_access,
    const SerialSessionStateLayout& state_layout,
    const SessionStateMemoryBinding& state_memory,
    PleEmbeddingLookupBackend& backend,
    PleEmbeddingLookupPrefetchState& prefetch,
    // False skips the read pre-issue: verify windows (their rows are warmed during the draft phase; an
    // admission-time issue of the whole window measured no gain) and prompt blocks (staged ahead already).
    bool preissue = true);

[[nodiscard]] PleHistoryHashResult finish_ple_embedding_lookup_prefetch(
    std::uint32_t input_token_id,
    std::uint64_t position,
    PleEmbeddingLookupBackend& backend,
    PleEmbeddingLookupPrefetchState& prefetch,
    std::span<std::byte> destination);

void cancel_ple_embedding_lookup_prefetch(
    PleEmbeddingLookupBackend& backend,
    PleEmbeddingLookupPrefetchState& prefetch) noexcept;

// STRIX_PLE_WINDOW_WARM (default on; =0, STRIX_QPF2K_DEFAULTS=0 or STRIX_BASELINE=1 off; effective only with a
// rolling-residency decode turn): the MTP draft loop reports the next verify window's
// input tokens as the host learns them (begin: row 0, the pending token; draft(k): row k + 1, draft k). Their PLE
// table pages are loaded into the decode read cache in the background; the window's lookups and bytes are unchanged.
namespace ple_window_warm {
[[nodiscard]] bool enabled() noexcept;
void begin(std::uint32_t token) noexcept;
void draft(std::uint32_t step, std::uint32_t token) noexcept;
}  // namespace ple_window_warm

}  // namespace strix
