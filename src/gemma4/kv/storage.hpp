#pragma once

#include "attn_core/kv_publication_plan.hpp"
#include "strix/attn/derived_prefix.hpp"
#include "strix/attn/partial_kv_commit.hpp"
#include "gemma4/kernels/ops.hpp"
#include "layout.hpp"
#include "gemma4/engine/native_memory.hpp"
#include <span>

namespace strix::gemma4::gpu {
struct Fp16Mirror; // kv/fp16_mirror.hpp
struct FlashPrefillPack; // prefill/target.hip (STRIX_G4_PREFILL_ATTN=flash)
// One immutable snapshot and one unpublished overlay per transaction/producer.
struct KvRead {
    const float* k = nullptr;
    const float* v = nullptr;
    const std::uint64_t* tags = nullptr;
    const float* overlay_k = nullptr;
    const float* overlay_v = nullptr;
    std::uint64_t frontier = 0, position = 0;
    std::uint32_t width = 0, slots = 0, candidate_rows = 0, window = 0;
    bool global = false;
};
struct KvWrite {
    float* k = nullptr;
    float* v = nullptr;
    std::uint32_t row = 0;
};
void store_overlay(const float* k, const float* v, const KvWrite* destinations, std::uint32_t rows, std::uint32_t width,
                   Queue q = nullptr);
void attention(const float* q, const KvRead* reads, std::uint32_t rows, std::uint32_t head_count, std::uint32_t dim,
               std::uint32_t score_stride, float* scores, float* maxima, float* partials, float* out,
               std::uint32_t* failure, Queue queue = nullptr, bool allow_fusion = true);

// Fused decode schedule (STRIX_G4_FUSED_ATTN, default on): the same values as
// normalize_and_rotate_heads + store_overlay and normalize_and_rotate_heads + attention, one launch
// each. They return false, enqueueing nothing, when the geometry is not admitted.
// Spans above STRIX_G4_FUSED_ATTN_CHUNKS use two chunk-parallel launches instead
// (scores with the query norm; partials with ordered max and last-block merge);
// counters holds rows*heads zeroed entries, scratch is sized as for attention().
bool kv_store(const float* k, const float* v, LinearView k_norm, const std::uint64_t* positions, const float* table,
              const KvWrite* destinations, std::uint32_t rows, std::uint32_t kv_heads, std::uint32_t dim, bool global,
              std::uint32_t* failure, Queue queue, bool parallel, bool bounded, bool intervals);
bool fused_attention(const float* q, LinearView q_norm, const std::uint64_t* positions, const float* table,
                     const KvRead* reads, std::uint32_t rows, std::uint32_t head_count, std::uint32_t dim,
                     std::uint32_t score_stride, bool global, float* out, std::uint32_t* failure, Queue queue,
                     bool parallel, bool bounded, bool intervals, float* scores = nullptr, float* maxima = nullptr,
                     float* partials = nullptr, std::uint32_t* counters = nullptr, A8Rows quant = {},
                     int kv_shared = -1);
// fused_attention with kv_store folded in (STRIX_G4_ATTN_KV_STORE, default on):
// only for passes in which every row is its transaction's only new position.
// Returns false, enqueueing nothing, when the single-launch span or geometry is
// not admitted; then kv_store and fused_attention run separately.
bool fused_attention_store(const float* q, LinearView q_norm, const float* k, const float* v, LinearView k_norm,
                           const KvWrite* destinations, std::uint32_t kv_heads, const std::uint64_t* positions,
                           const float* table, const KvRead* reads, std::uint32_t rows, std::uint32_t head_count,
                           std::uint32_t dim, std::uint32_t score_stride, bool global, float* out,
                           std::uint32_t* failure, Queue queue, bool parallel, bool bounded, bool intervals,
                           A8Rows quant = {});
bool fused_attention_enabled();
// STRIX_G4_ATTN_KV_SHARED: the long-span launches run every row and query head of
// one key/value chunk back to back (1), or one block serves a key/value head's
// query heads (2); by default one-row passes use 1 and larger passes 2.
// 0 = chunk-fastest blocks per row and head. Same bytes in every mode.
// kv_shared -1 follows the switch, 0..3 force a mode (tests).
bool attention_kv_shared_enabled();
int attention_kv_shared_mode();
[[nodiscard]] bool compact_checkpoint_enabled();

class DeviceStream {
  public:
    // Allocates exactly the admitted global context, plus sliding rings and absolute tags.
    explicit DeviceStream(const ModelConfig& config, std::uint32_t admitted_context);
    ~DeviceStream();
    DeviceStream(const DeviceStream&) = delete;
    DeviceStream& operator=(const DeviceStream&) = delete;
    [[nodiscard]] std::unique_ptr<KvTxn> begin();
    [[nodiscard]] std::uint64_t frontier() const;
    [[nodiscard]] std::string digest() const; // matches HostStream canonical logical digest
    // A new stream admitting `admitted` >= frontier() positions whose committed state is a byte copy of this one
    // (global slots [0, frontier), live sliding rows and their tags): same digest, same next passes.
    // The default also copies unused sliding slots. STRIX_G4_KV_COMPACT_CHECKPOINT=1 skips those slots.
    // Eager allocation, not page COW. Full rollback callers pass the ORIGINAL
    // admitted capacity, never just frontier(). A completed copy borrows no queue.
    [[nodiscard]] std::unique_ptr<DeviceStream> fork(std::uint32_t admitted) const;
    // Quiescent complete owner, including spare overlays and publication staging.
    // Derived FAST owners are explicitly unsupported, rather than undercharged.
    [[nodiscard]] std::optional<memory::Payload> memory_payload() const;
    // Upper bound for a NEW exact stream, eight-row spare overlays and constructor
    // tag staging. Does not query/create a device or allocate storage.
    [[nodiscard]] static std::optional<memory::Work> allocation_bound(const ModelConfig&, std::uint32_t admitted);
    // Read-only view of a producing layer: committed snapshot plus, when given, that transaction's current overlay
    // (position-tag checked by the reader). Additive; no layout change. Drafters never write KV.
    [[nodiscard]] KvView kv_view(std::uint32_t layer, const KvTxn* transaction = nullptr) const;
    // Host-side [row_begin, row_end) KV export/import for producer layers (window_ring).
    // Non-producer shared KV layers return 0 bytes and are no-ops (requiring empty buffers).
    // Payload per cache_rows::slot_spans span: K bytes, V bytes, uint64_t absolute slot tags.
    // Synchronous on `queue` (or the stream's writer queue when null). Callers advance_frontier after imports.
    [[nodiscard]] std::size_t range_bytes(std::uint32_t layer, std::uint64_t row_begin, std::uint64_t row_end) const;
    void export_rows(std::uint32_t layer, std::uint64_t row_begin, std::uint64_t row_end,
                     std::span<std::byte> out, Queue queue = nullptr) const;
    void import_rows(std::uint32_t layer, std::uint64_t row_begin, std::uint64_t row_end,
                     std::span<const std::byte> in, Queue queue = nullptr);
    void advance_frontier(std::uint64_t row_end);
    // Decode attention form of this stream's global layers (strix::attn::cache_shadow::Form value: 0 exact, 1 f16,
    // 2 kv8), bound when the request is admitted: the pass reads the stream's form per row, so streams of different
    // forms share a decode pass. -1 (default) = unbound: the process form (STRIX_G4_DECODE_ATTN) applies. Call it
    // before the first pass (the mirror form is fixed at its first sync).
    void bind_decode_attention(std::int32_t form);
    [[nodiscard]] std::int32_t decode_attention() const;
    struct Impl;

  private:
    std::shared_ptr<Impl> impl_;
    friend class DeviceTarget;
};
namespace detail {
struct Cache {
    Buffer k, v, tags;
    std::uint32_t width = 0, slots = 0;
    bool global = false;
};
struct Overlay {
    Buffer k, v;
};
using attn_core::kv_publication::Publication;
using attn_core::kv_publication::PublishOrder;
[[nodiscard]] PublishOrder publish_order(); // default ordered; STRIX_G4_KV_PUBLISH_GRID=1 selects grid
// `descriptors` is device memory; launches on `queue` (nullptr = null stream) without synchronizing.
void launch_publication(const Publication* descriptors, unsigned producers, std::uint64_t start, unsigned rows,
                        PublishOrder order, void* queue);
} // namespace detail
struct DeviceStream::Impl {
    ModelConfig config;
    std::uint32_t admitted = 0;
    std::uint64_t frontier = 0;
    // A pipeline receiver has only the live suffix of remote rings at handoff.
    std::uint64_t complete_at = 0;
    bool busy = false, poisoned = false;
    bool pooled = true;
    bool publish_batch = true;
    Buffer publication;
    // STRIX_G4_KV_QUEUE (default on, read when the stream is created): the stream has no queue of its own. Each pass
    // that writes its overlay (decode target, many-row prefill) names its own queue here, and the commit publishes
    // on that queue (descriptors staged in pinned memory) and synchronizes only it; the prefix-cache fork and the
    // digest reads use it too. No null-stream work, no synchronous copy and no extra HIP queue. Off: the previous
    // null-stream path.
    bool writer_queue = false;
    Queue queue = nullptr; // borrowed: the queue of the last pass that wrote this stream (never created or destroyed here)
    void* pinned_publication = nullptr;
    // FAST readers only (kv/fp16_mirror.hpp): FP16 halves of the committed global rows; empty on a new or forked
    // stream, never read by the exact routes.
    std::shared_ptr<Fp16Mirror> fp16_mirror;
    std::int32_t decode_attention = -1; // DeviceStream::bind_decode_attention
    // FAST flash prefill only. Global packs start empty on a new stream or fork.
    // The transaction advances their valid prefixes only after KV publication.
    std::shared_ptr<FlashPrefillPack> flash_pack;
    Impl() = default;
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    ~Impl();
    std::vector<detail::Cache> cache;
    std::vector<detail::Overlay> spare_overlay;
    struct Txn final : KvTxn {
        std::shared_ptr<Impl> stream;
        std::uint64_t start;
        std::vector<detail::Overlay> overlay;
        std::vector<attn::DerivedPrefix::Update> flash_updates;
        attn::PartialKvCommit coverage;
        std::size_t rows = 0;
        std::size_t reserved = 0;
        bool evaluated = false, published = false, failed = false;
        explicit Txn(std::shared_ptr<Impl> s);
        ~Txn() override;
        [[nodiscard]] std::uint64_t frontier() const override { return start; }
        void reserve_rows(std::size_t count) override;
        void commit(std::size_t prefix_count) override;
        [[nodiscard]] KvRead read(std::uint32_t producer, std::uint64_t position) const;
    };
};
} // namespace strix::gemma4::gpu
