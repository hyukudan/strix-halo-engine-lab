#pragma once

#include "strix/session/prompt_windows.hpp"

#include "strix/attn/cache_rows.hpp"
#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/kv_storage.hpp"
#include "strix/session/kv.hpp"
#include "strix/session/kv_capacity.hpp"
#include "strix/session/staged_commit_counters.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace strix::session {

struct KvAppendChunk {
    unsigned first_position;
    unsigned rows;
};

// Prepared K/V are contiguous [row][head][feature]. The staged table maps
// absolute positions to writable physical rows in one stable slab.
struct PreparedPagedKvAppend {
    const void* keys = nullptr;
    const void* values = nullptr;
    lowprec::KvQRowSelection selection{};
    std::uint64_t first_position = 0;
    std::uint64_t generation = 0;
    unsigned rows = 0;
    bool fp32_input = false;
};

template <class T>
constexpr std::size_t cache_buffer_elements(std::uint64_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
        throw std::length_error("resident buffer exceeds host address space");
    return static_cast<std::size_t>(count);
}

// Stream loops below test stream != count: a visit with no convolution stream (Streams == 0) then compiles no unsigned
// comparison against zero (nvcc rejects that under -Werror).
constexpr std::uint64_t checked_cache_bytes(std::uint64_t count, std::uint64_t item_bytes) {
    if (item_bytes != 0U && count > UINT64_MAX / item_bytes)
        throw std::length_error("resident cache byte size overflows");
    return count * item_bytes;
}

constexpr std::uint64_t add_cache_bytes(std::uint64_t a, std::uint64_t b) {
    if (a > UINT64_MAX - b) throw std::length_error("resident cache byte size overflows");
    return a + b;
}

struct RowPageGroup {
    unsigned slots{};
    std::size_t directory_offset{};
    std::uint64_t block_bytes{};
    unsigned block_rows = attn::kv_grouped_rows::page_rows;
    constexpr unsigned blocks() const {
        return 1U + (slots - 1U) / block_rows;
    }
};

template <std::size_t Streams>
struct VisitCacheLayout {
    static constexpr auto stream_count = Streams;
    attn::cache_rows::Rows kv{};
    unsigned kv_rows{};
    std::array<unsigned, Streams> convolution_widths{};
    unsigned window{};
    std::uint64_t kv_offset{};
    std::array<std::uint64_t, Streams> convolution_offsets{};
    unsigned history_rows{};
    strix::kv::Form kv_form = strix::kv::Form::bf16;
    KvTailRows placement{};
    std::uint64_t host_kv_offset{};
    unsigned head_dim{};
    unsigned page_group{};
    std::uint64_t page_key_offset{};

    constexpr std::size_t kv_row_words() const {
        if (head_dim != 0U)
            return attn::kv_grouped_rows::stride(kv_form, kv.width, head_dim) / sizeof(std::uint16_t);
        return kv_form == strix::kv::Form::bf16 ? kv.width
            : attn::kv_grouped_rows::Fp8{kv.width}.stride() / sizeof(std::uint16_t);
    }
    constexpr std::uint64_t kv_elements() const { return checked_cache_bytes(kv_rows, kv_row_words()); }
    constexpr std::uint64_t kv_bytes() const {
        return checked_cache_bytes(kv_elements(), 2U * sizeof(std::uint16_t));
    }
    constexpr std::uint64_t convolution_elements(std::size_t stream) const {
        if constexpr (Streams == 0U) {  // no stream: every index is out of range (and no unreachable product for MSVC)
            static_cast<void>(stream);
            throw std::out_of_range("visit cache layout: no convolution stream");
        } else {
            return std::uint64_t{history_rows} * convolution_widths.at(stream);
        }
    }
};

// A launch can write all its rows before the first query reads the old tail.
template <std::size_t Streams>
constexpr VisitCacheLayout<Streams> make_visit_cache_layout(
    unsigned context, unsigned max_chunk, unsigned width, unsigned window,
    std::array<unsigned, Streams> history_widths, unsigned history_rows) {
    const auto need = window != 0U ? std::uint64_t{window} - 1U + max_chunk : 0U;
    // If rounding can reach or exceed context the full cache is sufficient.
    const unsigned slots = need != 0U && need < context &&
                                   need <= std::numeric_limits<unsigned>::max() / 2U + 1U
                               ? attn::cache_rows::window_ring(window, max_chunk) : 0U;
    const unsigned ring = slots < context ? slots : 0U;
    return {{width, ring}, ring == 0U ? context : ring, history_widths, window, 0, {}, history_rows};
}

// Compact rings are for bindings whose dense readers address by modulo.
// The window and the entire newly appended chunk must coexist for rollback.
enum class VisitRingCapacity { power_of_two, dense_append };

// Traits declares Visit, schedule(), index(Visit), valid(Visit) and
// layout(Visit, context, max_chunk). Each scheduled visit has its own slice.
template <class Traits>
class VisitCachePlan {
public:
    using Visit = typename Traits::Visit;
    static constexpr auto visits() { return Traits::schedule(); }
    using Layout = decltype(Traits::layout(Visit{}, 0U, 0U));

    constexpr VisitCachePlan(unsigned context, unsigned max_chunk, kv::Form form = kv::Form::bf16,
                             unsigned host_tail_rows = 0U, unsigned paged_head_dim = 0U,
                             VisitRingCapacity ring_capacity = VisitRingCapacity::power_of_two,
                             unsigned block_rows = attn::kv_grouped_rows::page_rows)
        : context_(context), max_chunk_(max_chunk), form_(form) {
        if (context == 0U || max_chunk == 0U || max_chunk > context)
            throw std::invalid_argument("invalid session cache context or chunk size");
        if (paged_head_dim != 0U ? (!attn::kv_grouped_rows::supported(form) || host_tail_rows != 0U ||
                                     paged_head_dim % attn::kv_grouped_rows::Fp8::group != 0U)
                                 : (form != kv::Form::bf16 && form != attn::kv_grouped_rows::Fp8::form))
            throw std::invalid_argument("unsupported resident visit cache form or placement");
        if (block_rows != attn::kv_grouped_rows::page_rows &&
            block_rows != attn::kv_grouped_rows::prefix_page_rows)
            throw std::invalid_argument("unsupported resident KV page width");
        for (const auto visit : visits()) {
            auto layout = Traits::layout(visit, context_, max_chunk_);
            const auto dense_ring = std::uint64_t{layout.window} + max_chunk_;
            if (ring_capacity == VisitRingCapacity::dense_append && layout.window != 0U && dense_ring < context_) {
                layout.kv.ring = static_cast<unsigned>(dense_ring);
                layout.kv_rows = layout.kv.ring;
            }
            if (form == attn::kv_grouped_rows::Fp8::form &&
                layout.kv.width % attn::kv_grouped_rows::Fp8::group != 0U)
                throw std::invalid_argument("FP8 KV width must be a multiple of the group size");
            layout.kv_form = form;
            layout.head_dim = paged_head_dim;
            if (paged_head_dim != 0U) {
                if (layout.kv_row_words() == 0U)
                    throw std::invalid_argument("invalid paged KV head geometry");
                unsigned group = 0U;
                while (group < page_groups_ && pages_[group].slots != layout.kv_rows) ++group;
                auto& page = pages_[group];
                if (group == page_groups_) {
                    page.slots = layout.kv_rows;
                    page.block_rows = form == kv::Form::nvfp4_g16_paged ? attn::kv_grouped_rows::page_rows_for(form)
                                                                        : block_rows;
                    page.directory_offset = page_entries_;
                    page_entries_ += page.blocks();
                    ++page_groups_;
                }
                layout.page_group = group;
                layout.page_key_offset = page.block_bytes;
                page.block_bytes = add_cache_bytes(page.block_bytes, checked_cache_bytes(
                    page.block_rows, layout.kv_row_words() * 2U * sizeof(std::uint16_t)));
            }
            layout.placement = plan_kv_host_tail(layout.kv_rows, host_tail_rows, layout.window != 0U);
            layout.kv_offset = kv_elements_;
            layout.host_kv_offset = host_kv_elements_;
            kv_elements_ = add_cache_bytes(kv_elements_, checked_cache_bytes(layout.placement.device, layout.kv_row_words()));
            host_kv_elements_ = add_cache_bytes(host_kv_elements_,
                checked_cache_bytes(layout.placement.host, layout.kv_row_words()));
            for (std::size_t stream = 0; stream != layout.convolution_offsets.size(); ++stream) {
                layout.convolution_offsets[stream] = convolution_elements_;
                convolution_elements_ = add_cache_bytes(convolution_elements_, layout.convolution_elements(stream));
            }
            layouts_[Traits::index(visit)] = layout;
        }
    }

    constexpr bool admits(unsigned first, unsigned count) const {
        return count != 0U && count <= max_chunk_ && admits_sequence(first, count);
    }

    constexpr bool admits_sequence(unsigned first, std::size_t count) const {
        return first < context_ && count != 0U && count <= context_ - first;
    }
    constexpr unsigned max_chunk() const { return max_chunk_; }

    static constexpr bool valid(Visit visit) { return Traits::valid(visit); }

    constexpr const Layout& visit(Visit visit) const {
        if (!valid(visit)) throw std::invalid_argument("invalid session cache visit");
        return layouts_[Traits::index(visit)];
    }

    constexpr kv::Form kv_form() const { return form_; }
    constexpr std::uint64_t kv_elements_per_plane() const { return kv_elements_; }
    constexpr std::uint64_t host_kv_elements_per_plane() const { return host_kv_elements_; }
    constexpr bool paged() const { return page_groups_ != 0U; }
    constexpr std::size_t page_entries() const { return page_entries_; }
    constexpr auto page_groups() const { return std::span(pages_).first(page_groups_); }

    constexpr std::uint64_t device_kv_bytes() const {
        if (paged()) {
            auto bytes = checked_cache_bytes(page_entries_, sizeof(std::uintptr_t));
            for (const auto& group : page_groups())
                bytes = add_cache_bytes(bytes, checked_cache_bytes(group.blocks(), group.block_bytes));
            return bytes;
        }
        return checked_cache_bytes(kv_elements_, 2U * sizeof(std::uint16_t));
    }
    constexpr std::uint64_t host_kv_bytes() const {
        return checked_cache_bytes(host_kv_elements_, 2U * sizeof(std::uint16_t));
    }
    constexpr std::uint64_t kv_bytes() const { return add_cache_bytes(device_kv_bytes(), host_kv_bytes()); }
    constexpr std::uint64_t convolution_elements() const { return convolution_elements_; }
    // Elements of one input row of every convolution stream of every visit. A convolution tape for staged
    // chunks of up to R rows holds R times this many floats.
    constexpr std::uint64_t convolution_row_elements() const {
        std::uint64_t total = 0;
        for (const auto entry : visits())
            for (const auto width : layouts_[Traits::index(entry)].convolution_widths) total += width;
        return total;
    }
    constexpr std::uint64_t convolution_bytes() const { return checked_cache_bytes(convolution_elements_, sizeof(float)); }
    constexpr std::uint64_t resident_bytes() const { return add_cache_bytes(kv_bytes(), convolution_bytes()); }
    constexpr std::size_t kv_checkpoint_elements() const {
        std::uint64_t count = 0;
        for (const auto& layout : layouts_)
            if (layout.kv.ring != 0U) count += 2U * layout.kv_row_words();
        return cache_buffer_elements<std::uint16_t>(count);
    }

private:
    unsigned context_;
    unsigned max_chunk_;
    kv::Form form_;
    std::uint64_t kv_elements_ = 0;
    std::uint64_t host_kv_elements_ = 0;
    std::uint64_t convolution_elements_ = 0;
    std::array<Layout, Traits::schedule().size()> layouts_{};
    std::array<RowPageGroup, Traits::schedule().size()> pages_{};
    std::size_t page_entries_ = 0U;
    unsigned page_groups_ = 0U;
};

struct KvRowPlanes {
    std::span<std::uint16_t> keys;
    std::span<std::uint16_t> values;
    std::span<std::uint16_t> host_keys{};
    std::span<std::uint16_t> host_values{};
    const std::uintptr_t* page_table{};
    const std::uintptr_t* host_page_table{};
    void* page_owner{};
    void (*ensure_pages)(void*, unsigned, unsigned){};
};

struct VisitKvRows {
    std::uint16_t* keys{};
    std::uint16_t* values{};
    unsigned slots{};
    bool wrapped{};
    kv::Form form = kv::Form::bf16;
    std::uint16_t* host_keys{};
    std::uint16_t* host_values{};
    unsigned device_slots{};
    attn::kv_grouped_rows::Pages pages{};
    attn::kv_grouped_rows::Pages host_pages{};  // host mirror of the paged visit's directory
    kv::Writer writer = kv::Writer::standard;  // writer variant of `form` (kv::effective_writer of the process writer)
};

template <class Plan>
VisitKvRows slice_kv_visit(const Plan& plan, typename Plan::Visit visit, KvRowPlanes planes) {
    if (!plan.valid(visit)) return {};
    if (plan.paged()) {
        if (!planes.page_table || !planes.host_page_table || !planes.ensure_pages) return {};
        const auto& layout = plan.visit(visit);
        const auto group = plan.page_groups()[layout.page_group];
        const auto key = static_cast<std::size_t>(layout.page_key_offset);
        const auto value = key + group.block_rows * layout.kv_row_words() * sizeof(std::uint16_t);
        return {nullptr, nullptr, layout.kv_rows, layout.kv.ring != 0U, layout.kv_form,
                nullptr, nullptr, layout.kv_rows,
                {planes.page_table + group.directory_offset, key, value, {}, group.block_rows},
                {planes.host_page_table + group.directory_offset, key, value, {}, group.block_rows},
                kv::effective_writer(layout.kv_form, kv::process_writer())};
    }
    const auto host_words = plan.host_kv_elements_per_plane();
    if (planes.keys.size() < plan.kv_elements_per_plane() ||
        planes.values.size() < plan.kv_elements_per_plane() || planes.keys.data() == planes.values.data() ||
        planes.host_keys.size() < host_words || planes.host_values.size() < host_words ||
        (host_words != 0U && planes.host_keys.data() == planes.host_values.data()))
        return {};
    const auto& layout = plan.visit(visit);
    return {planes.keys.data() + layout.kv_offset, planes.values.data() + layout.kv_offset,
            layout.kv_rows, layout.kv.ring != 0U, layout.kv_form,
            layout.placement.host ? planes.host_keys.data() + layout.host_kv_offset : nullptr,
            layout.placement.host ? planes.host_values.data() + layout.host_kv_offset : nullptr,
            layout.placement.device, {}, {}, kv::effective_writer(layout.kv_form, kv::process_writer())};
}

// Host-side transfers split a logical row span at physical block boundaries.
template <class Region>
void visit_page_regions(attn::kv_grouped_rows::Pages pages, unsigned start, std::uint64_t rows,
                         bool value, std::size_t stride, Region region) {
    const auto block = pages.block_rows;
    while (rows != 0U) {
        const auto count = std::min<std::uint64_t>(rows, block - start % block);
        region(std::span(reinterpret_cast<std::byte*>(pages.row(start, value, stride)),
                         cache_buffer_elements<std::byte>(count * stride)));
        rows -= count;
        if (rows != 0U) start += static_cast<unsigned>(count);
    }
}

// The persistent state of one visit as element ranges of the session planes, for moving it between devices (the
// pair's state relay to a single decoder, strix/pair/layer_pipeline.hpp relay_state). Backend-neutral: the binder
// copies each range with its own device API, the sender and the receiver walk the same list (same plan, same
// committed frontier), so the concatenated bytes are the message. KV: the committed rows of a full cache (slot =
// position); of a windowed ring only the last `window` committed positions (one or two slot spans, position % ring):
// the windowed reader reads no older row (cache_rows window_ring), so the rest of the ring is not state. At 32K with an
// 8192-row chunk a 2048-window ring has 16384 slots: 8x fewer bytes. Keys then values. Convolution: every stream's
// history rows. Rows beyond the frontier are not state (the next append overwrites them before a read).
enum class VisitStatePlane : std::uint8_t { keys, values, history };
struct VisitStateRegion {
    VisitStatePlane plane{};
    std::uint64_t offset{};    // elements from the plane base
    std::uint64_t elements{};
    std::size_t element_bytes{};
    constexpr std::uint64_t bytes() const { return elements * element_bytes; }
};
template <class Plan>
std::vector<VisitStateRegion> visit_state_regions(const Plan& plan, typename Plan::Visit visit, unsigned committed,
                                                 bool live_ring_only = true) {
    if (!plan.valid(visit)) throw std::invalid_argument("visit state regions: invalid visit");
    const auto& layout = plan.visit(visit);
    std::vector<VisitStateRegion> out;
    const std::uint64_t width = plan.paged() ? layout.kv_row_words() : layout.kv.width;
    const bool ring = layout.kv.ring != 0U;
    const std::uint64_t p1 = ring ? (live_ring_only ? committed : layout.kv_rows)
                                  : std::min<std::uint64_t>(committed, layout.kv_rows);
    const std::uint64_t p0 = ring && live_ring_only && layout.window != 0U && p1 > layout.window ? p1 - layout.window : 0U;
    const auto spans = attn::cache_rows::slot_spans(layout.kv, p0, p1);
    for (const auto plane : {VisitStatePlane::keys, VisitStatePlane::values})
        for (unsigned i = 0; i < spans.count; ++i)
            if (spans.span[i].rows != 0U)
                out.push_back({plane, layout.kv_offset + spans.span[i].slot * width, spans.span[i].rows * width,
                               sizeof(std::uint16_t)});
    for (std::size_t stream = 0; stream < layout.convolution_offsets.size(); ++stream)
        if (const auto n = layout.convolution_elements(stream); n != 0U)
            out.push_back({VisitStatePlane::history, layout.convolution_offsets[stream], n, sizeof(float)});
    return out;
}
template <class Plan>
std::uint64_t visit_state_bytes(const Plan& plan, typename Plan::Visit visit, unsigned committed, bool live_ring_only = true) {
    std::uint64_t total = 0;
    for (const auto& r : visit_state_regions(plan, visit, committed, live_ring_only)) total += r.bytes();
    return total;
}

// One visit's handoff regions for a single window [p0, p1) (pair context-parallel window ring, strix/pair/window_ring.hpp):
// every KV slot written by positions [p0, p1) (clamped to the ring when p1 - p0 > ring) plus every convolution history
// stream (fixed-size recurrent state, overwritten whole on load).
template <class Plan>
std::vector<VisitStateRegion> visit_state_row_regions(const Plan& plan, typename Plan::Visit visit,
                                                      std::uint64_t p0, std::uint64_t p1) {
    if (!plan.valid(visit)) throw std::invalid_argument("visit state row regions: invalid visit");
    if (p1 < p0) throw std::invalid_argument("visit state row regions: inverted range");
    const auto& layout = plan.visit(visit);
    std::vector<VisitStateRegion> out;
    const std::uint64_t width = plan.paged() ? layout.kv_row_words() : layout.kv.width;
    const auto end = layout.kv.ring != 0U ? p1 : std::min<std::uint64_t>(p1, layout.kv_rows);
    const auto spans = attn::cache_rows::slot_spans(layout.kv, p0, end);
    for (const auto plane : {VisitStatePlane::keys, VisitStatePlane::values})
        for (unsigned i = 0; i < spans.count; ++i)
            if (spans.span[i].rows != 0U)
                out.push_back({plane, layout.kv_offset + spans.span[i].slot * width, spans.span[i].rows * width,
                               sizeof(std::uint16_t)});
    for (std::size_t stream = 0; stream < layout.convolution_offsets.size(); ++stream)
        if (const auto n = layout.convolution_elements(stream); n != 0U)
            out.push_back({VisitStatePlane::history, layout.convolution_offsets[stream], n, sizeof(float)});
    return out;
}
template <class Plan>
std::uint64_t visit_state_row_bytes(const Plan& plan, typename Plan::Visit visit,
                                    std::uint64_t p0, std::uint64_t p1) {
    std::uint64_t total = 0;
    for (const auto& r : visit_state_row_regions(plan, visit, p0, p1)) total += r.bytes();
    return total;
}

template <std::size_t Streams>
struct VisitCacheRows {
    VisitKvRows kv;
    std::array<std::span<float>, Streams> history;
    // Convolution tape of a staged append, [rows][width] per stream: the work writes the input row r of each
    // convolution stream at tape[stream][r * width, (r + 1) * width) in addition to its usual history update.
    // Empty when the append records no tape (then the work writes nothing extra).
    std::array<std::span<float>, Streams> tape{};
};

// CPU reference storage grows dense visits by the written frontier. Windowed
// visits and their recurrent histories are allocated at the admitted size.
template <class Element, std::size_t Streams>
struct GrowingVisitCache {
    std::vector<Element> keys;
    std::vector<Element> values;
    std::array<std::vector<float>, Streams> history;

    void prepare(const VisitCacheLayout<Streams>& layout, unsigned position) {
        const auto rows = layout.kv.ring == 0U ? position + 1U : layout.kv.ring;
        const auto elements = cache_buffer_elements<Element>(std::uint64_t{rows} * layout.kv.width);
        keys.resize(elements);
        values.resize(elements);
        for (std::size_t stream = 0; stream != Streams; ++stream)
            history[stream].resize(cache_buffer_elements<float>(layout.convolution_elements(stream)));
    }
};

// The append ring holds window-1 prior rows alongside the new chunk. Preserve
// the additional oldest row to recover the entire old last-position window.
template <std::size_t Streams>
constexpr bool overwrites_committed_row(const VisitCacheLayout<Streams>& layout, KvAppendChunk chunk) {
    return layout.kv.ring != 0U && chunk.rows > layout.kv.ring - std::min(layout.window, chunk.first_position);
}

// True when two spans share at least one byte (empty spans share none). Used for the scratch-aliasing
// contracts of staged appends; the spans are compared as address ranges.
template <class A, class B>
inline bool spans_overlap(std::span<A> a, std::span<B> b) noexcept {
    if (a.empty() || b.empty()) return false;
    const auto a0 = reinterpret_cast<std::uintptr_t>(a.data());
    const auto b0 = reinterpret_cast<std::uintptr_t>(b.data());
    return a0 < b0 + b.size_bytes() && b0 < a0 + a.size_bytes();
}

// One externally serialized physical lane, borrowing disjoint caller-owned
// state and scratch. Backend copy/finish enqueue and drain one stream. Publish
// the frontier only after work, completion and reply validation succeed.
template <class Plan>
class KvStore::RowAppendState {
public:
    using Visit = typename Plan::Visit;
    using Layout = typename Plan::Layout;
    using VisitRows = VisitCacheRows<Layout::stream_count>;
    struct AppendGroup {
        RowAppendState* state;
        KvAppendChunk chunk;
        // The chunk holds prompt rows of a kept prompt window (serve::CohortGroup::prompt_window) inside a verify
        // pass: a backend whose prompt rows take a route of their own keeps it for these rows.
        bool prompt_window = false;
    };

    // Every lane of a batch is present, distinct and admits its chunk; writes nothing. A cohort that runs as several
    // append_batch passes calls it over the whole cohort first, so a bad lane in a later pass is refused before any
    // pass writes.
    static void require_batch(std::span<const AppendGroup> groups) {
        if (groups.empty()) throw std::invalid_argument("empty resident append batch");
        for (std::size_t i = 0; i < groups.size(); ++i) {
            const auto& group = groups[i];
            if (!group.state || std::ranges::any_of(groups.first(i), [&](const auto& prior) {
                    return prior.state == group.state;
                }))
                throw std::invalid_argument("invalid or duplicate resident append lane");
            group.state->require_append(group.chunk);
        }
    }

    // Each contiguous group belongs to a different lane. Work enqueues all
    // groups on one stream; publish all frontiers after one completion and
    // reply validation. A failed batch retires all its lanes, so it needs no
    // history or ring rollback images.
    template <class Finish, class Work, class Validate>
    static void append_batch(std::span<const AppendGroup> groups, Finish finish, Work work, Validate validate) {
        require_batch(groups);
        for (const auto& group : groups) group.state->ensure_pages(group.chunk);
        bool completed = false;
        try {
            work();
            finish();
            completed = true;
            validate();
        } catch (...) {
            for (const auto& group : groups) group.state->poison();
            if (!completed) {
                try { finish(); } catch (...) {}
            }
            throw;
        }
        for (const auto& group : groups) group.state->committed_ += group.chunk.rows;
    }

    // One lane of a staged batch: its chunk and its OWN checkpoint workspaces (disjoint from every other lane's
    // workspaces, histories and tapes), which hold the lane's rollback images until its commit_staged.
    struct StagedGroup {
        RowAppendState* state;
        KvAppendChunk chunk;
        std::span<float> history_checkpoint;
        std::span<std::uint16_t> kv_checkpoint;
        bool lag = false;  // stage on the lane's lag slot over its staged head (append(..., lag = true))
        bool publish = false;  // checkpoint for rollback, then commit the whole chunk once validated
    };

    // Staged batch (the mixed verify pass of a cohort): ONE work over several lanes' windows, each lane left staged
    // exactly as its own append(..., stage = true) would leave it, so each lane then keeps its own prefix with
    // commit_staged (a taped lane by copies; otherwise restore and a replay of that lane alone). Every lane's
    // checkpoints are taken first, then the tape choice is made per lane by append's rule (the chunk fits the lane's
    // bound tape and saved no ring row); the work sees each lane's tape through visit(). A failure before the work
    // wrote only scratch (nothing published, no lane changed); a failed work, finish or validation retires every lane
    // of the batch, as append_batch does. Optional certain lanes share the work
    // and publish their complete chunks while the verify lanes stay staged.
    // A caller can supply the successful completion boundary when independent
    // epilogue work can overlap readback. Failed work still drains the backend.
    // A restore fence permits retry after a rejected mixed submission. All its
    // lanes must have checkpoints, and the fence must only check stream health.
    template <class Backend, class Work, class Validate, class Complete = std::nullptr_t,
              class RestoreFence = std::nullptr_t>
    static void stage_batch(Backend& backend, std::span<const StagedGroup> groups, Work work, Validate validate,
                            std::span<const AppendGroup> certain = {}, Complete complete = nullptr,
                            RestoreFence restore_fence = nullptr) {
        if (groups.empty()) throw std::invalid_argument("empty resident staged batch");
        if constexpr (!std::is_same_v<RestoreFence, std::nullptr_t>) {
            if (!certain.empty() || std::ranges::any_of(groups, &StagedGroup::lag))
                throw std::invalid_argument("resident rollback requires checkpointed, unlagged lanes");
        }
        if (!certain.empty()) require_batch(certain);
        for (std::size_t i = 0; i < groups.size(); ++i) {
            const auto& group = groups[i];
            if (!group.state || std::ranges::any_of(groups.first(i), [&](const auto& prior) {
                    return prior.state == group.state;
                }))
                throw std::invalid_argument("invalid or duplicate resident staged lane");
            if (group.lag && group.publish) throw std::invalid_argument("lagged resident lane cannot publish directly");
            if (group.lag) group.state->require_lagged_append(group.chunk, group.history_checkpoint, group.kv_checkpoint);
            else group.state->require_append(group.chunk);
            if (group.history_checkpoint.size() < group.state->history_.size())
                throw std::invalid_argument("incomplete resident history checkpoint workspace");
            if (std::ranges::any_of(certain, [&](const AppendGroup& item) { return item.state == group.state; }))
                throw std::invalid_argument("resident lane is both certain and staged");
        }
        for (const auto& group : groups) {
            if (spans_overlap(group.history_checkpoint, group.kv_checkpoint))
                throw std::invalid_argument("staged batch lane shares its checkpoint workspaces");
            // A lane's rollback images may not alias any lane's resident state, nor another lane's images.
            const auto check_state = [&](const RowAppendState& o) {
                if (spans_overlap(group.history_checkpoint, o.history_) || spans_overlap(group.kv_checkpoint, o.history_) ||
                    spans_overlap(group.history_checkpoint, o.tape_) || spans_overlap(group.kv_checkpoint, o.tape_) ||
                    spans_overlap(group.history_checkpoint, o.kv_.keys) || spans_overlap(group.kv_checkpoint, o.kv_.keys) ||
                    spans_overlap(group.history_checkpoint, o.kv_.values) || spans_overlap(group.kv_checkpoint, o.kv_.values) ||
                    spans_overlap(group.history_checkpoint, o.kv_.host_keys) || spans_overlap(group.kv_checkpoint, o.kv_.host_keys) ||
                    spans_overlap(group.history_checkpoint, o.kv_.host_values) || spans_overlap(group.kv_checkpoint, o.kv_.host_values))
                    throw std::invalid_argument("staged batch checkpoint overlaps a lane's resident state");
            };
            for (const auto& item : certain) check_state(*item.state);
            for (const auto& other : groups) {
                check_state(*other.state);
                if (&other != &group &&
                    (spans_overlap(group.history_checkpoint, other.history_checkpoint) ||
                     spans_overlap(group.kv_checkpoint, other.kv_checkpoint) ||
                     spans_overlap(group.history_checkpoint, other.kv_checkpoint)))
                    throw std::invalid_argument("staged batch lanes share a checkpoint workspace");
            }
        }
        for (const auto& group : groups) group.state->ensure_pages(group.chunk);
        for (const auto& item : certain) item.state->ensure_pages(item.chunk);
        struct Taken {
            std::span<const float> history;
            KvBackups kv;
            bool tape;
        };
        std::vector<Taken> taken;
        taken.reserve(groups.size());
        try {
            for (const auto& group : groups) {
                auto& s = *group.state;
                const auto histories = group.history_checkpoint.first(s.history_.size());
                const auto backups = s.make_kv_backups(group.chunk, group.kv_checkpoint);
                backend.copy(std::span<const float>(s.history_), histories);
                for (const auto& backup : backups) {
                    if (backup.saved.empty()) break;
                    backend.copy(std::span<const std::uint16_t>(backup.target), backup.saved);
                }
                // A lagged window never overwrites the tape of a taped head window.
                taken.push_back({histories, backups, !group.publish && group.chunk.rows <= s.tape_rows_ && backups.front().saved.empty() &&
                                                         !(group.lag && s.pending_->taped)});
            }
        } catch (...) {
            // Only scratch has been written: drain; no lane changed (a failed drain retires the lanes).
            for (const auto& group : groups) group.state->drain_or_poison([&] { backend.finish(); });
            throw;
        }
        bool completed = false;
        try {
            for (std::size_t i = 0; i < groups.size(); ++i)
                groups[i].state->taping_ = taken[i].tape ? groups[i].chunk.rows : 0U;
            work();
            for (const auto& group : groups) group.state->taping_ = 0U;
            if constexpr (std::is_same_v<Complete, std::nullptr_t>) backend.finish();
            else complete();
            completed = true;
            validate();
        } catch (...) {
            for (const auto& group : groups) group.state->taping_ = 0U;
            if constexpr (!std::is_same_v<RestoreFence, std::nullptr_t>) {
                try {
                    if (!completed) restore_fence();
                    for (std::size_t i = 0; i < groups.size(); ++i) {
                        backend.copy(taken[i].history, groups[i].state->history_);
                        for (const auto& backup : taken[i].kv) {
                            if (backup.saved.empty()) break;
                            backend.copy(std::span<const std::uint16_t>(backup.saved), backup.target);
                        }
                    }
                    restore_fence();
                } catch (...) {
                    for (const auto& group : groups) group.state->poison();
                    try { restore_fence(); } catch (...) {}
                }
            } else {
                for (const auto& group : groups) group.state->poison();
                for (const auto& item : certain) item.state->poison();
                if (!completed) {
                    try { backend.finish(); } catch (...) {}
                }
            }
            throw;
        }
        for (std::size_t i = 0; i < groups.size(); ++i) {
            const auto& group = groups[i];
            if (group.publish) group.state->committed_ += group.chunk.rows;
            else (group.lag ? group.state->lagged_ : group.state->pending_).emplace(
                Pending{group.chunk.rows, taken[i].history, taken[i].kv, false, taken[i].tape});
        }
        for (const auto& item : certain) item.state->committed_ += item.chunk.rows;
    }

    RowAppendState(Plan plan, KvRowPlanes kv, std::span<float> history)
        : plan_(std::move(plan)), kv_(kv), history_(history) {
        const auto first = slice_kv_visit(plan_, Plan::visits().front(), kv_);
        if ((!first.keys && !first.pages) ||
            history_.size() < plan_.convolution_elements())
            throw std::invalid_argument("incomplete resident session storage");
        history_ = history_.first(static_cast<std::size_t>(plan_.convolution_elements()));
        if (spans_overlap(kv_.host_keys, kv_.host_values) ||
            spans_overlap(kv_.host_keys, kv_.keys) || spans_overlap(kv_.host_keys, kv_.values) ||
            spans_overlap(kv_.host_values, kv_.keys) || spans_overlap(kv_.host_values, kv_.values) ||
            spans_overlap(kv_.host_keys, history_) || spans_overlap(kv_.host_values, history_))
            throw std::invalid_argument("aliased resident KV host tail");
    }

    RowAppendState(const RowAppendState&) = delete;
    RowAppendState& operator=(const RowAppendState&) = delete;

    const Plan& plan() const { return plan_; }
    unsigned committed() const { return committed_; }

    // Borrow the matching host and device directories after ensure_pages().
    std::pair<const std::uintptr_t*, std::span<const std::uintptr_t>> paged_attention_table(std::size_t group) const {
        const auto groups = plan_.page_groups();
        if (!kv_.page_table || !kv_.host_page_table || group >= groups.size()) return {};
        const auto geometry = groups[group];
        const auto offset = geometry.directory_offset;
        return {kv_.page_table + offset, {kv_.host_page_table + offset, geometry.blocks()}};
    }

    // The caller has restored the mutable planes of this physical slot.
    // Append-only rows before the new frontier are already resident.
    void rewind_checkpoint(unsigned rows) {
        if (poisoned_ || staged() || unresolved_count_ != 0U || rows > committed_)
            throw std::logic_error("invalid resident checkpoint frontier");
        committed_ = rows;
    }
    // A cross-lane checkpoint supplies the prefix planes of a fresh state.
    void adopt_checkpoint(unsigned rows) {
        if (poisoned_ || staged() || unresolved_count_ != 0U || committed_ != 0U || !plan_.admits_sequence(0U, rows))
            throw std::logic_error("invalid shared resident checkpoint frontier");
        committed_ = rows;
    }
    bool staged() const { return pending_.has_value(); }
    // Rows of the staged head window (0 when nothing is staged): a lagged window starts at committed() + this.
    unsigned staged_rows() const { return pending_ ? pending_->rows : 0U; }
    bool poisoned() const { return poisoned_; }
    void poison() noexcept { poisoned_ = true; }

    // Mutable slices are for the transaction's work callback.
    VisitRows visit(Visit visit) const {
        const auto& layout = plan_.visit(visit);
        VisitRows rows{slice_kv_visit(plan_, visit, kv_), {}, {}};
        for (std::size_t stream = 0; stream != rows.history.size(); ++stream) {
            rows.history[stream] = history_.subspan(static_cast<std::size_t>(layout.convolution_offsets[stream]),
                                                   static_cast<std::size_t>(layout.convolution_elements(stream)));
            if (taping_ != 0U)
                rows.tape[stream] = tape_.subspan(static_cast<std::size_t>(tape_offset(visit, stream)),
                                                  std::size_t{taping_} * layout.convolution_widths[stream]);
        }
        return rows;
    }

    std::uint64_t convolution_row_elements() const { return plan_.convolution_row_elements(); }

    // Convolution tape (optional, caller-owned scratch). Contract of a convolution history: the last
    // history_rows input rows of the stream, oldest first. A staged append of up to `rows` rows then records
    // its input rows (VisitCacheRows::tape) and a partial commit rebuilds every history by copies:
    //   history <- last history_rows rows of (history before the append ++ tape rows [0, keep)),
    // which is the history a serial append of the kept rows leaves when the kept rows' inputs are those of the
    // staged rows (row-invariant forward). It is used only when the staged chunk saved no ring-KV row; otherwise
    // the commit keeps the replay. An empty span unbinds. The tape must not share memory with the resident
    // history (rejected here); a staged append whose checkpoint workspaces share memory with it keeps the replay.
    void bind_convolution_tape(std::span<float> tape, unsigned rows) {
        if (staged()) throw std::logic_error("bind the convolution tape outside a staged append");
        if (tape.empty() || rows == 0U) {
            tape_ = {};
            tape_rows_ = 0U;
            return;
        }
        if (tape.size() / rows < convolution_row_elements())
            throw std::invalid_argument("incomplete resident convolution tape");
        if (spans_overlap(tape, history_))
            throw std::invalid_argument("convolution tape overlaps the resident history");
        tape_ = tape;
        tape_rows_ = rows;
    }
    unsigned convolution_tape_rows() const { return tape_rows_; }
    // Rows of the chunk being staged whose work records the tape (0 = none); read by a work that tapes on the device.
    unsigned taping_rows() const noexcept { return taping_; }
    const float* convolution_tape_data() const noexcept { return tape_.data(); }

    void require_append(KvAppendChunk chunk) const {
        if (poisoned_ || staged() || unresolved_count_ != 0U || chunk.first_position != committed_ ||
            !plan_.admits(chunk.first_position, chunk.rows))
            throw std::invalid_argument("invalid resident append frontier");
    }

    // One device runs the stages of a layer-range split one after another over the same window (the pair self-cut
    // identity run): after a stage that does not end the walk, the frontier steps back over its `rows` so the next stage
    // appends the same positions. Each stage writes only its own layers' rows and histories, so nothing is restored.
    void reopen_last(unsigned rows) {
        if (poisoned_ || staged() || unresolved_count_ != 0U || rows == 0U || rows > committed_)
            throw std::invalid_argument("invalid resident append reopen");
        committed_ -= rows;
    }

    // Pair window ring: advance the frontier past window rows computed by the peer rank whose cache rows are imported
    // over the ring link before any later window or decode step reads them.
    void advance_frontier(unsigned rows) {
        if (poisoned_ || staged() || unresolved_count_ != 0U || rows == 0U || !plan_.admits_sequence(committed_, rows))
            throw std::invalid_argument("invalid resident append advance");
        committed_ += rows;
    }

    // If a later chunk fails after earlier publication, prevent a retry from
    // appending the prefix twice. tail_rows: see prompt_windows::append_chunks (the final chunk absorbs a remainder of
    // up to tail_rows); chunk_limit + tail_rows must fit the plan's chunk capacity.
    template <class Token, class Append>
    unsigned append_sequence(std::span<const Token> tokens, Append append, unsigned chunk_limit = 0U,
                             unsigned tail_rows = 0U) {
        const auto max_chunk = chunk_limit == 0U ? plan_.max_chunk() : chunk_limit;
        if (max_chunk > plan_.max_chunk() || tail_rows > plan_.max_chunk() - max_chunk)
            throw std::invalid_argument("resident append chunk exceeds the plan");
        const auto first = committed_;
        try {
            unsigned result{};
            prompt_windows::append_chunks(tokens, max_chunk, [&](auto chunk, bool last) {
                result = append(chunk, last);
            }, tail_rows);
            return result;
        } catch (...) {
            if (committed_ != first) poison();
            throw;
        }
    }

    template <class Finish>
    void drain_or_poison(Finish finish) noexcept {
        try {
            finish();
        } catch (...) {
            poison();
        }
    }

    template <class Backend, class Work, class Validate, class AfterSubmit = std::nullptr_t>
    void append(Backend& backend, KvAppendChunk chunk, std::span<float> history_checkpoint,
                std::span<std::uint16_t> kv_checkpoint, Work work, Validate validate, AfterSubmit after_submit = nullptr,
                bool stage = false, bool lag = false) {
        if (lag) require_lagged_append(chunk, history_checkpoint, kv_checkpoint);
        else if (unresolved_count_ != 0U) require_device_positioned_append(chunk, history_checkpoint, kv_checkpoint, stage);
        else require_append(chunk);
        stage = stage || lag;
        if (history_checkpoint.size() < history_.size())
            throw std::invalid_argument("incomplete resident history checkpoint workspace");
        ensure_pages(chunk);
        const auto finish = [&] { backend.finish(); };
        const auto abandon_capture = [&] {
            if constexpr (requires { backend.abandon_capture(); }) return backend.abandon_capture();
            else return false;
        };
        const auto complete = [&] {
            if constexpr (!std::is_same_v<AfterSubmit, std::nullptr_t>) after_submit();
            finish();
            validate();
        };
        if constexpr (requires { backend.try_step_graph(chunk, work); }) {
            // A discarded capture never wrote state. Once graph submission is
            // attempted, failure retires the session just like eager completion.
            // A staged append keeps its checkpoints and uses the separate window hook below.
            try {
                if (!stage && backend.try_step_graph(chunk, work)) {
                    complete();
                    committed_ += chunk.rows;
                    return;
                }
            } catch (...) {
                abandon_capture();
                poison();
                throw;
            }
        }

        const auto histories = history_checkpoint.first(history_.size());
        const auto backups = make_kv_backups(chunk, kv_checkpoint);
        // A tape covers only a staged append whose KV writes cannot evict
        // committed rows. In this case the history checkpoint has fixed addresses.
        // A lagged window never overwrites the tape of a taped head window.
        const bool tape = stage && chunk.rows <= tape_rows_ && backups.front().saved.empty() &&
                          !spans_overlap(tape_, histories) && !spans_overlap(tape_, kv_checkpoint) &&
                          !(lag && pending_->taped);
        const auto checkpoint_history = [&] { backend.copy(std::span<const float>(history_), histories); };
        bool graph_checkpoint = false;
        if constexpr (requires { backend.captures_window_checkpoint(); })
            graph_checkpoint = tape && backend.captures_window_checkpoint();
        try {
            if (!graph_checkpoint) checkpoint_history();
            for (const auto& backup : backups) {
                if (backup.saved.empty()) break;
                backend.copy(std::span<const std::uint16_t>(backup.target), backup.saved);
            }
        } catch (...) {
            // Only scratch has been written. Drain the borrowed allocations.
            abandon_capture();
            drain_or_poison(finish);
            throw;
        }
        try {
            taping_ = tape ? chunk.rows : 0U;
            bool graphed = false;
            if constexpr (requires { backend.try_window_graph(chunk, work, tape); }) {
                if (graph_checkpoint) {
                    auto checkpointed_work = [&] {
                        checkpoint_history();
                        work();
                    };
                    graphed = backend.try_window_graph(chunk, checkpointed_work, tape);
                } else if (stage) {
                    graphed = backend.try_window_graph(chunk, work, tape);
                }
            }
            if (!graphed) {
                if (graph_checkpoint) checkpoint_history();
                work();
            }
            taping_ = 0U;
        } catch (...) {
            taping_ = 0U;
            const bool abandoned = abandon_capture();
            if (graph_checkpoint) {
                // The checkpoint may have been part of an uncertain submission.
                // Its bytes cannot be used to restore this session.
                poison();
                drain_or_poison(finish);
                throw;
            }
            if (abandoned) {
                // Neither the checkpoints nor the mutations were submitted.
                drain_or_poison(finish);
                throw;
            }
            try {
                finish();
                restore(backend, histories, backups);
                finish();
            } catch (...) {
                abandon_capture();
                poison();
                drain_or_poison(finish);
            }
            throw;
        }
        try {
            if constexpr (requires { backend.submit_capture(); }) backend.submit_capture();
            complete();
        } catch (...) {
            abandon_capture();
            poison();
            throw;
        }
        if (lag) lagged_.emplace(Pending{chunk.rows, histories, backups, false, tape});
        else if (stage) pending_.emplace(Pending{chunk.rows, histories, backups, false, tape});
        else committed_ += chunk.rows;
    }

    [[nodiscard]] bool admits_resident_tape(KvAppendChunk chunk, std::span<const float> checkpoint,
        std::span<const std::uint16_t> kv_checkpoint) const {
        if (chunk.rows > tape_rows_ || checkpoint.size() < history_.size() ||
            spans_overlap(tape_, checkpoint) || spans_overlap(tape_, kv_checkpoint)) return false;
        for (const auto visit : Plan::visits())
            if (overwrites_committed_row(plan_.visit(visit), chunk)) return false;
        return true;
    }

    // A completed device preview owns an in-stream history checkpoint at
    // this frontier. No committed KV row was replaced. Adopt it only after
    // the caller checked the reply and lease.
    void adopt_resident_tape(KvAppendChunk chunk, std::span<const float> checkpoint) {
        require_append(chunk);
        if (!admits_resident_tape(chunk, checkpoint, {}) || spans_overlap(history_, checkpoint) ||
            spans_overlap(kv_.keys, checkpoint) || spans_overlap(kv_.values, checkpoint) ||
            spans_overlap(kv_.host_keys, checkpoint) || spans_overlap(kv_.host_values, checkpoint))
            throw std::invalid_argument("invalid resident preview checkpoint");
        pending_.emplace(Pending{chunk.rows, checkpoint.first(history_.size()), {}, false, true});
    }

    // Describe the ordered device rebuild of the convolution histories.
    template <class Stream>
    void visit_resident_history(std::span<const float> checkpoint, Stream stream) const {
        for (const auto visit : Plan::visits()) {
            const auto& layout = plan_.visit(visit);
            const auto rows = layout.history_rows;
            for (std::size_t channel = 0U; channel < layout.convolution_widths.size(); ++channel) {
                const auto width = layout.convolution_widths[channel];
                if (rows == 0U || width == 0U) continue;
                const auto offset = static_cast<std::size_t>(layout.convolution_offsets[channel]);
                stream(history_.data() + offset, checkpoint.data() + offset, tape_.data() + tape_offset(visit, channel),
                       rows, width);
            }
        }
    }

    // The device work already rebuilt a shorter prefix from the tape and the
    // checkpoint. The caller checked the completion and the reply's lease.
    void publish_resident_tape(unsigned keep) {
        if (poisoned_ || !pending_ || !pending_->taped || pending_->external || lagged_ || keep == 0U ||
            keep > pending_->rows)
            throw std::invalid_argument("invalid resident taped prefix");
        staged_commit_counters().count_resident_tape(keep, pending_->rows);
        committed_ += keep;
        pending_.reset();
    }

    // Full acceptance publishes the existing append. Partial acceptance of a
    // taped chunk rebuilds convolution history from the checkpoint and tape.
    // An untaped chunk restores its checkpoint and replays the kept rows.
    template <class Backend, class Replay>
    void commit_staged(Backend& backend, unsigned keep, Replay replay) {
        validate_staged_prefix(keep);
        const auto first = committed_;
        const bool replay_prefix = staged_prefix_needs_replay(keep);
        if (!pending_->overrun) staged_commit_counters().count(keep, pending_->rows, pending_->taped);
        try {
            const bool lag_copied = settle_lag(backend, keep);
            if (copy_staged_prefix(backend, keep, *pending_) || lag_copied) backend.finish();
            pending_.reset();
            if (replay_prefix) {
                const auto replay_begin = std::chrono::steady_clock::now();
                replay(keep);
                staged_commit_counters().add_replay(std::chrono::steady_clock::now() - replay_begin);
                if (committed_ != first + keep || staged())
                    throw std::logic_error("resident replay did not publish the requested prefix");
            } else {
                committed_ = first + keep;
            }
            pending_ = std::exchange(lagged_, std::nullopt);
        } catch (...) {
            lagged_.reset();
            poison();
            drain_or_poison([&] { backend.finish(); });
            throw;
        }
    }

    struct StagedPrefix {
        RowAppendState* state;
        std::span<const std::uint32_t> tokens;
        unsigned keep;
    };

    [[nodiscard]] std::span<const float> staged_history_repair(unsigned keep) const noexcept {
        if (poisoned_ || !pending_ || !pending_->taped || keep == 0U || keep >= pending_->rows) return {};
        return pending_->history;
    }

    // Independent slots share the copy completion fence. Validate the whole
    // batch before touching resident state and publish copy-only frontiers
    // after completion. Replay uses the existing per-slot append contract.
    // An optional repair submits the history rebuild of every prefix with a
    // staged_history_repair() image, or returns false before touching state.
    template <class Backend, class Replay, class Repair = std::nullptr_t>
    static void commit_staged_batch(Backend& backend, std::span<const StagedPrefix> prefixes, Replay replay,
                                    Repair repair = nullptr) {
        for (std::size_t i = 0; i < prefixes.size(); ++i) {
            const auto& prefix = prefixes[i];
            if (!prefix.state || std::ranges::any_of(prefixes.first(i), [&](const auto& prior) {
                    return prior.state == prefix.state;
                }))
                throw std::invalid_argument("invalid or duplicate resident staged prefix");
            prefix.state->validate_staged_prefix(prefix.keep);
            if (prefix.tokens.size() != prefix.state->pending_->rows)
                throw std::invalid_argument("resident staged prefix tokens do not match its window");
        }
        try {
            // A lagged window over a partially kept head is rolled back first (last staged, first restored).
            bool lag_copied = false;
            for (const auto& prefix : prefixes) lag_copied |= prefix.state->settle_lag(backend, prefix.keep);
            bool repaired = false;
            if constexpr (!std::is_same_v<Repair, std::nullptr_t>) repaired = repair(prefixes);
            bool copied = repaired || lag_copied;
            for (const auto& prefix : prefixes) {
                auto& state = *prefix.state;
                if (!state.staged_prefix_needs_replay(prefix.keep) &&
                    !(repaired && !state.staged_history_repair(prefix.keep).empty()))
                    copied |= state.copy_staged_prefix(backend, prefix.keep, *state.pending_);
            }
            if (copied) backend.finish();
            for (const auto& prefix : prefixes) {
                auto& state = *prefix.state;
                if (state.staged_prefix_needs_replay(prefix.keep)) {
                    state.commit_staged(backend, prefix.keep, [&](unsigned kept) {
                        replay(state, prefix.tokens.first(kept));
                    });
                } else {
                    if (!state.pending_->overrun)
                        staged_commit_counters().count(prefix.keep, state.pending_->rows, state.pending_->taped);
                    state.committed_ += prefix.keep;
                    state.pending_ = std::exchange(state.lagged_, std::nullopt);
                }
            }
        } catch (...) {
            for (const auto& prefix : prefixes) {
                prefix.state->poison();
                prefix.state->pending_.reset();
                prefix.state->lagged_.reset();
            }
            try { backend.finish(); } catch (...) {}
            throw;
        }
    }

    // Pending window: the work writes caller-owned pending storage only (it never writes the resident
    // histories or KV rows), so no checkpoint is taken and a rejected suffix needs no restore and no
    // replay. The window stays staged until commit_pending. A failed work or validation drains the
    // backend and leaves the frontier and the resident state as they were (nothing was published).
    // A backend with a step graph receives the window through try_step_graph, exactly like append: its
    // lowering learns the window width there (a width-R graph), and the work runs eagerly only when the
    // backend declines the graph. No checkpoint is needed either way, so a pending window may be graphed.
    template <class Backend, class Work, class Validate>
    void append_pending(Backend& backend, KvAppendChunk chunk, Work work, Validate validate) {
        require_append(chunk);
        ensure_pages(chunk);
        try {
            bool graphed = false;
            if constexpr (requires { backend.try_step_graph(chunk, work); }) {
                try {
                    graphed = backend.try_step_graph(chunk, work);
                } catch (...) {
                    if constexpr (requires { backend.abandon_capture(); }) (void)backend.abandon_capture();
                    throw;
                }
            }
            if (!graphed) work();
            backend.finish();
            validate();
        } catch (...) {
            drain_or_poison([&] { backend.finish(); });
            throw;
        }
        pending_.emplace(Pending{chunk.rows, {}, {}, true, false});
    }

    // Publish the kept prefix of a pending window: publish(keep) copies rows [0, keep) of the window
    // (KV rows and the convolution history after row keep - 1) into the resident state, then the
    // frontier moves by keep. keep = 0 discards the window without a copy. A failed publication may
    // have written part of the prefix, so it poisons the session.
    template <class Publish>
    void commit_pending(unsigned keep, Publish publish) {
        if (poisoned_ || !pending_ || !pending_->external || keep > pending_->rows)
            throw std::invalid_argument("invalid resident pending prefix");
        pending_.reset();
        if (keep == 0U) return;
        try {
            publish(keep);
        } catch (...) {
            poison();
            throw;
        }
        committed_ += keep;
    }

    // Depth-2 ring of staged windows. A lagged window (round N+1) is staged by append(..., lag = true) on top of the
    // uncommitted head (round N) at the frontier its full acceptance would reach, with its own checkpoints. Committing
    // the head with keep == rows promotes the lagged window to head; with keep < rows the lagged window is an overrun:
    // it is restored first (LIFO), the head commits exactly as without it, and the overrun stays as a head that admits
    // only keep 0. abort_lagged() rolls the lagged window back while the head is still staged.
    bool lagged() const { return lagged_.has_value(); }
    bool overrun() const { return pending_ && pending_->overrun; }

    // Device-positioned lag: round N+1 logically starts at committed + keep_N. When the head kept keep_N < rows, the
    // overrun stub (its lagged window restored by settle_lag) is repaired by re-running the window at the committed
    // frontier through the same staged append as a synchronous stage (chunk.first_position == committed()), so its KV
    // rows, convolution history and tape are bitwise those of staging it there directly. The window keeps its shape.
    // The stub is dropped only once the re-run is staged; a re-run that throws poisons the state (the stub cannot
    // stand for a window that may have been partly written).
    template <class Backend, class Work, class Validate>
    void repair_overrun(Backend& backend, KvAppendChunk chunk, std::span<float> history_checkpoint,
                        std::span<std::uint16_t> kv_checkpoint, Work work, Validate validate) {
        if (poisoned_ || !pending_ || !pending_->overrun || lagged_ || chunk.first_position != committed_ ||
            chunk.rows != pending_->rows)
            throw std::invalid_argument("invalid resident lagged window repair");
        auto stub = std::move(pending_);
        pending_.reset();
        try {
            append(backend, chunk, history_checkpoint, kv_checkpoint, std::move(work), std::move(validate), nullptr,
                   true);
        } catch (...) {
            if (!pending_) pending_ = std::move(stub);
            poison();
            throw;
        }
    }

    // Device commit by accepted length (no host keep, no extra verify pass). Round N's keep lives only in device
    // memory. commit_staged_device() hands the taped head window to `enqueue(window_rows, checkpoint)`, which must
    // enqueue, on the work's stream, the device selection of every convolution history by keep (the regions are
    // visit_resident_history(checkpoint, ...); src/cuda/core/spec_kv_rollback.hpp enqueue_spec_kv_commit stores
    // resident_history_value(checkpoint, tape, keep) for keep < window_rows and advances the lane's device committed
    // length by keep). KV rows past keep are not restored: a taped window evicted no committed ring row, so they lie
    // past the device frontier and the next window overwrites them. After the call the head is no longer staged; its
    // keep is unresolved until reconcile_device_commit(keep) applies the lagged reply to the host mirror (committed()
    // lags the device by the unresolved keeps). Round N+1 may be staged before that through append(..., stage = true)
    // at chunk.first_position == device_frontier_bound() (committed() plus the unresolved windows' rows, the frontier
    // of full acceptance): the host validates pages and ring eviction over the union of the unresolved windows and
    // the new one, and the work writes at the device committed length, which is <= the bound. The new window must be
    // taped (its own checkpoint is copied after the selection on the same stream). The resulting state with keep k is
    // bitwise the state of commit_staged_batch with keep k. At most kDeviceCommitDepth keeps are unresolved; a host
    // commit (commit_staged / commit_staged_batch), a plain append, a lagged append or a rewind waits for the
    // reconcile. A throwing enqueue poisons the state (the selection may be partly submitted).
    static constexpr unsigned kDeviceCommitDepth = 2U;

    [[nodiscard]] bool admits_device_commit() const noexcept {
        return !poisoned_ && pending_ && pending_->taped && !pending_->external && !pending_->overrun && !lagged_ &&
               unresolved_count_ < kDeviceCommitDepth;
    }

    template <class Enqueue>
    void commit_staged_device(Enqueue enqueue) {
        if (!admits_device_commit()) throw std::invalid_argument("invalid resident device commit");
        const auto rows = pending_->rows;
        try {
            enqueue(rows, pending_->history);
        } catch (...) {
            poison();
            throw;
        }
        unresolved_[(unresolved_first_ + unresolved_count_) % kDeviceCommitDepth] = rows;
        ++unresolved_count_;
        pending_.reset();
    }

    [[nodiscard]] unsigned unresolved_device_commits() const noexcept { return unresolved_count_; }
    [[nodiscard]] unsigned device_frontier_bound() const noexcept {
        unsigned bound = committed_;
        for (unsigned i = 0; i < unresolved_count_; ++i) bound += unresolved_[(unresolved_first_ + i) % kDeviceCommitDepth];
        return bound;
    }

    // Apply the oldest unresolved device keep (oldest first, from the lagged reply) to the host mirror.
    void reconcile_device_commit(unsigned keep) {
        if (poisoned_ || unresolved_count_ == 0U) throw std::invalid_argument("no resident device commit to reconcile");
        const auto rows = unresolved_[unresolved_first_];
        if (keep > rows) {
            poison();
            throw std::invalid_argument("resident device keep exceeds its window");
        }
        staged_commit_counters().count(keep, rows, true);
        committed_ += keep;
        unresolved_first_ = (unresolved_first_ + 1U) % kDeviceCommitDepth;
        --unresolved_count_;
    }

    template <class Backend>
    void abort_lagged(Backend& backend) {
        if (poisoned_ || !lagged_ || lagged_->overrun) throw std::invalid_argument("no resident lagged window");
        try {
            if (copy_staged_prefix(backend, 0U, *lagged_)) backend.finish();
            lagged_.reset();
        } catch (...) {
            lagged_.reset();
            poison();
            drain_or_poison([&] { backend.finish(); });
            throw;
        }
    }

private:
    struct KvBackup {
        std::span<std::uint16_t> target;
        std::span<std::uint16_t> saved;
    };
    using KvBackups = std::array<KvBackup, 2U * Plan::visits().size()>;
    struct Pending {
        unsigned rows;
        std::span<const float> history;
        KvBackups kv;
        bool external;  // pending window: nothing to restore, commit by publication
        bool taped;
        bool overrun = false;  // lagged window already rolled back under a partially kept head: keep 0 only
    };

    void require_lagged_append(KvAppendChunk chunk, std::span<const float> history_checkpoint,
                               std::span<const std::uint16_t> kv_checkpoint) const {
        if (poisoned_ || !pending_ || pending_->external || pending_->overrun || lagged_ ||
            chunk.first_position != committed_ + pending_->rows || !plan_.admits(chunk.first_position, chunk.rows))
            throw std::invalid_argument("invalid resident lagged append frontier");
        // The head and lagged windows together evict no ring row live at the head's frontier, so the lagged window
        // saves no ring row and a partially kept head finds every row it keeps visible.
        const KvAppendChunk both{committed_, pending_->rows + chunk.rows};
        for (const auto visit : Plan::visits())
            if (overwrites_committed_row(plan_.visit(visit), both))
                throw std::invalid_argument("resident lagged window would evict a row of the head's window");
        bool shared = spans_overlap(history_checkpoint, pending_->history) ||
                      spans_overlap(kv_checkpoint, pending_->history);
        for (const auto& backup : pending_->kv)
            shared = shared || spans_overlap(history_checkpoint, backup.saved) || spans_overlap(kv_checkpoint, backup.saved);
        if (shared) throw std::invalid_argument("lagged checkpoint shares the head window's checkpoint");
    }

    // A window staged over unresolved device commits: positioned at the full-acceptance bound, checked over the union
    // of the unresolved windows and itself (pages, no committed ring row evicted), and taped.
    void require_device_positioned_append(KvAppendChunk chunk, std::span<const float> history_checkpoint,
                                          std::span<const std::uint16_t> kv_checkpoint, bool stage) const {
        const auto bound = device_frontier_bound();
        if (poisoned_ || staged() || !stage || chunk.first_position != bound || chunk.rows == 0U ||
            chunk.rows > tape_rows_ || !plan_.admits(chunk.first_position, chunk.rows) ||
            spans_overlap(tape_, history_checkpoint) || spans_overlap(tape_, kv_checkpoint) ||
            spans_overlap(history_, history_checkpoint))
            throw std::invalid_argument("invalid resident device-positioned append");
        const KvAppendChunk both{committed_, bound - committed_ + chunk.rows};
        for (const auto visit : Plan::visits())
            if (overwrites_committed_row(plan_.visit(visit), both))
                throw std::invalid_argument("resident device-positioned window would evict a committed row");
        ensure_pages(both);
    }

    // Before the head commits keep rows: a lagged window that the keep overruns is restored (enqueued) and becomes
    // an overrun stub. Returns whether copies were enqueued.
    template <class Backend>
    bool settle_lag(Backend& backend, unsigned keep) {
        if (!lagged_ || lagged_->overrun || keep == pending_->rows) return false;
        const bool copied = copy_staged_prefix(backend, 0U, *lagged_);
        // The stub is built only after the copy was enqueued: a throwing copy leaves the lagged window as it was, and
        // the caller's catch resets it and poisons the state.
        lagged_.emplace(Pending{lagged_->rows, {}, {}, false, false, true});
        return copied;
    }

    void validate_staged_prefix(unsigned keep) const {
        if (poisoned_ || !pending_ || pending_->external || keep > pending_->rows || (pending_->overrun && keep != 0U) ||
            unresolved_count_ != 0U)
            throw std::invalid_argument("invalid resident staged prefix");
    }

    [[nodiscard]] bool staged_prefix_needs_replay(unsigned keep) const {
        return keep != 0U && keep < pending_->rows && !pending_->taped;
    }

    template <class Backend>
    bool copy_staged_prefix(Backend& backend, unsigned keep, const Pending& window) {
        if (keep == window.rows || window.overrun) return false;
        if (window.taped) advance_histories(backend, window.history, keep);
        else restore(backend, window.history, window.kv);
        return true;
    }

    // Element offset of (visit, stream) in the tape: streams of visits in schedule order, tape_rows_ rows each.
    std::uint64_t tape_offset(Visit target, std::size_t target_stream) const {
        std::uint64_t offset = 0;
        const auto* wanted = &plan_.visit(target);  // Visit needs no operator==: layouts are unique per visit
        for (const auto visit : Plan::visits()) {
            const auto& layout = plan_.visit(visit);
            const auto& widths = layout.convolution_widths;
            for (std::size_t stream = 0; stream != widths.size(); ++stream) {
                if (&layout == wanted && stream == target_stream) return offset;
                offset += std::uint64_t{tape_rows_} * widths[stream];
            }
        }
        throw std::invalid_argument("convolution tape visit is not scheduled");
    }

    // history <- last h rows of (base ++ tape[0, keep)) for every stream; base is the pre-append checkpoint.
    template <class Backend>
    void advance_histories(Backend& backend, std::span<const float> base, unsigned keep) {
        for (const auto visit : Plan::visits()) {
            const auto& layout = plan_.visit(visit);
            const std::size_t h = layout.history_rows;
            for (std::size_t stream = 0; stream != layout.convolution_widths.size(); ++stream) {
                const std::size_t width = layout.convolution_widths[stream];
                if (h == 0U || width == 0U) continue;
                const auto at = static_cast<std::size_t>(layout.convolution_offsets[stream]);
                const auto history = history_.subspan(at, h * width);
                const auto tape = std::span<const float>(tape_).subspan(
                    static_cast<std::size_t>(tape_offset(visit, stream)), std::size_t{keep} * width);
                if (keep >= h) {
                    backend.copy(tape.subspan((keep - h) * width), history);
                } else {
                    // Older history rows shift down by `keep`; the kept rows fill the newest slots.
                    if (keep != 0U) {
                        backend.copy(base.subspan(at + keep * width, (h - keep) * width),
                                     history.first((h - keep) * width));
                        backend.copy(tape, history.subspan((h - keep) * width));
                    } else {
                        backend.copy(base.subspan(at, h * width), history);
                    }
                }
            }
        }
    }

    template <class Backend>
    void restore(Backend& backend, std::span<const float> histories, const KvBackups& backups) {
        backend.copy(histories, history_);
        for (const auto& backup : backups) {
            if (backup.saved.empty()) break;
            backend.copy(std::span<const std::uint16_t>(backup.saved), backup.target);
        }
    }

    void ensure_pages(KvAppendChunk chunk) const {
        if (kv_.ensure_pages) kv_.ensure_pages(kv_.page_owner, chunk.first_position, chunk.rows);
    }

    KvBackups make_kv_backups(KvAppendChunk chunk, std::span<std::uint16_t> scratch) const {
        KvBackups backups{};
        std::size_t count = 0;
        for (const auto visit : Plan::visits()) {
            const auto& layout = plan_.visit(visit);
            if (!overwrites_committed_row(layout, chunk)) continue;
            const auto width = layout.kv_row_words();
            if (scratch.size() / width < 2U)
                throw std::invalid_argument("incomplete resident KV checkpoint workspace");
            const auto position = chunk.first_position - std::min(layout.window, chunk.first_position);
            const auto slot = attn::cache_rows::slot(layout.kv, position);
            const auto offset = static_cast<std::size_t>(layout.kv_offset + slot * width);
            const auto view = slice_kv_visit(plan_, visit, kv_);
            for (const bool value : {false, true}) {
                const auto plane = value ? kv_.values : kv_.keys;
                const auto row = view.host_pages ? std::span(reinterpret_cast<std::uint16_t*>(
                    view.host_pages.row(static_cast<unsigned>(slot), value, width * sizeof(std::uint16_t))), width)
                    : plane.subspan(offset, width);
                backups[count++] = {row, scratch.first(width)};
                scratch = scratch.subspan(width);
            }
        }
        return backups;
    }

    const Plan plan_;
    KvRowPlanes kv_;
    std::span<float> history_;
    std::span<float> tape_;
    std::optional<Pending> pending_;
    std::optional<Pending> lagged_;  // second ring slot: staged on top of pending_
    unsigned committed_ = 0;
    unsigned tape_rows_ = 0;
    unsigned taping_ = 0;  // rows of the staged chunk whose work records the tape, else 0
    std::array<unsigned, kDeviceCommitDepth> unresolved_{};  // rows of device-committed windows awaiting their keep
    unsigned unresolved_first_ = 0;
    unsigned unresolved_count_ = 0;
    bool poisoned_ = false;
};

// Allocation batches keep a contiguous device run on cold prefill. Each
// logical page has its own owner, so a fork or a ring wrap detaches only the
// physical pages it will write. A table upload takes a snapshot of its host
// range before returning and orders publication before the first device
// consumer; clones are ordered on the same stream.
template <class Plan, template <class> class Buffer>
class ResidentRowPages {
    using Allocation = Buffer<std::uint8_t>;
    struct Page {
        std::shared_ptr<Allocation> allocation;
        std::size_t offset;
        [[nodiscard]] std::uint8_t* data() const { return allocation->span().data() + offset; }
    };
    using Pages = KvPages<Page>;

public:
    using Upload = std::function<void(std::span<const std::uintptr_t>, std::span<std::uintptr_t>)>;
    using Copy = std::function<void(std::span<const std::uint8_t>, std::span<std::uint8_t>)>;
    using Snapshot = std::vector<typename Pages::Snapshot>;

    ResidentRowPages(const Plan& plan, Upload upload, Copy copy, bool coalesce_uploads = false)
        : plan_(plan), upload_(std::move(upload)), copy_(std::move(copy)), directory_(plan.page_entries()),
          host_(plan.page_entries()), coalesce_uploads_(coalesce_uploads) {
        if (!upload_) throw std::invalid_argument("missing resident KV table upload");
        groups_.reserve(plan.page_groups().size());
        for (const auto& geometry : plan.page_groups()) {
            const auto bytes = cache_buffer_elements<std::uint8_t>(geometry.block_bytes);
            groups_.emplace_back([this, bytes](const Page& source) {
                if (!copy_) throw std::logic_error("missing resident KV page clone");
                auto storage = std::make_shared<Allocation>(bytes);
                copy_({source.data(), bytes}, storage->span());
                return std::make_unique<Page>(Page{std::move(storage), 0U});
            });
        }
    }

    ResidentRowPages(const ResidentRowPages&) = delete;
    ResidentRowPages& operator=(const ResidentRowPages&) = delete;

    void reset() {
        for (auto& group : groups_) {
            // The previous generation's entries stay dirty: the first publication of the new slot clears them on
            // the device too, so a replayed graph never sees a released page address.
            const std::size_t used = group.pages.size();
            group.pages.clear();
            group.dirty = used != 0U ? std::size_t{0} : no_dirty;
            group.dirty_end = used;
            group.shared = false;
        }
        std::ranges::fill(host_, 0U);
        mapped_through_ = 0U;
        has_shared_pages_ = false;
        // Every used entry is republished before any read of the new slot.
    }

    void ensure(unsigned first, unsigned rows) {
        const auto geometries = plan_.page_groups();
        if (geometries.empty() || rows == 0U) return;
        const unsigned needed = 1U + (first + rows - 1U) / geometries.front().block_rows;
        if (!has_shared_pages_ && needed <= mapped_through_) return;
        for (std::size_t i = 0; i < geometries.size(); ++i) {
            const auto& geometry = geometries[i];
            auto& group = groups_[i];
            const unsigned last = blocks_through(geometry, first + rows);
            const auto old_count = group.pages.size();
            if (last > old_count) {
                const auto bytes = cache_buffer_elements<std::uint8_t>(
                    checked_cache_bytes(last - old_count, geometry.block_bytes));
                auto allocation = std::make_shared<Allocation>(bytes);
                for (std::size_t page = old_count; page < last; ++page) {
                    const auto offset = static_cast<std::size_t>((page - old_count) * geometry.block_bytes);
                    group.pages.emplace(Page{allocation, offset});
                    bind(group, geometry, page);
                }
            }
            if (group.shared && old_count != 0U) {
                const unsigned slot = first % geometry.slots;
                const unsigned before_wrap = std::min(rows, geometry.slots - slot);
                detach(group, geometry, old_count, slot, before_wrap);
                detach(group, geometry, old_count, 0U, std::min(rows - before_wrap, slot));
            }
            if (!coalesce_uploads_) publish(group, geometry);
        }
        if (coalesce_uploads_) publish_dirty(geometries);
        mapped_through_ = std::max(mapped_through_, needed);
    }

    [[nodiscard]] std::uint64_t retained_bytes(unsigned rows) const {
        if (!copy_ || rows == 0U) return 0U;
        std::uint64_t bytes = 0U;
        const auto geometries = plan_.page_groups();
        for (std::size_t i = 0; i < geometries.size(); ++i) {
            const auto count = blocks_through(geometries[i], rows);
            const auto& pages = groups_[i].pages;
            if (count > pages.size()) return 0U;
            const Allocation* prior = nullptr;
            for (std::size_t page = 0; page < count; ++page) {
                const auto* allocation = pages.read(page).allocation.get();
                // Allocation batches can outlive the particular pages pinned by an entry.
                // Repeated runs after a detach may be charged twice; this is a conservative bound.
                if (allocation != prior)
                    bytes = add_cache_bytes(bytes, allocation->span().size_bytes());
                prior = allocation;
                bytes = add_cache_bytes(bytes, sizeof(Page) + sizeof(std::shared_ptr<Page>));
            }
        }
        return bytes;
    }

    [[nodiscard]] Snapshot capture(unsigned rows) {
        Snapshot saved;
        const auto geometries = plan_.page_groups();
        saved.reserve(geometries.size());
        for (std::size_t i = 0; i < geometries.size(); ++i) {
            auto& group = groups_[i];
            saved.push_back(group.pages.capture(blocks_through(geometries[i], rows)));
            group.shared = true;
            has_shared_pages_ = true;
        }
        return saved;
    }

    void restore(const Snapshot& saved, unsigned rows) {
        const auto geometries = plan_.page_groups();
        if (!copy_ || saved.size() != groups_.size())
            throw std::logic_error("incompatible resident KV directory");
        for (std::size_t i = 0; i < geometries.size(); ++i) {
            if (saved[i].size() != blocks_through(geometries[i], rows) || groups_[i].pages.size() != 0U)
                throw std::logic_error("incompatible resident KV frontier");
        }
        for (std::size_t i = 0; i < geometries.size(); ++i) {
            auto& group = groups_[i];
            group.pages.restore(saved[i]);
            group.shared = true;
            has_shared_pages_ = true;
            for (std::size_t page = 0; page < group.pages.size(); ++page) bind(group, geometries[i], page);
        }
        upload_(host_, directory_.span());
        for (auto& group : groups_) {
            group.dirty = no_dirty;
            group.dirty_end = 0U;
        }
    }

    KvRowPlanes planes() {
        KvRowPlanes out{};
        out.page_table = directory_.span().data();
        out.host_page_table = host_.data();
        out.page_owner = this;
        out.ensure_pages = [](void* owner, unsigned first, unsigned rows) {
            static_cast<ResidentRowPages*>(owner)->ensure(first, rows);
        };
        return out;
    }

private:
    static constexpr auto no_dirty = std::numeric_limits<std::size_t>::max();
    struct Group {
        explicit Group(typename Pages::Clone clone) : pages(std::move(clone)) {}
        Pages pages;
        std::size_t dirty = no_dirty, dirty_end = 0U;
        bool shared = false;
    };

    static unsigned blocks_through(const RowPageGroup& geometry, unsigned end) {
        return end == 0U ? 0U : 1U + (std::min(end, geometry.slots) - 1U) / geometry.block_rows;
    }

    void bind(Group& group, const RowPageGroup& geometry, std::size_t page) {
        auto& current = host_[geometry.directory_offset + page];
        const auto address = reinterpret_cast<std::uintptr_t>(group.pages.read(page).data());
        if (address == current) return;
        current = address;
        group.dirty = std::min(group.dirty, page);
        group.dirty_end = std::max(group.dirty_end, page + 1U);
    }

    void publish(Group& group, const RowPageGroup& geometry) {
        if (group.dirty == no_dirty) return;
        const auto offset = geometry.directory_offset + group.dirty;
        const auto count = group.dirty_end - group.dirty;
        upload_(std::span(host_).subspan(offset, count), directory_.span().subspan(offset, count));
        group.dirty = no_dirty;
        group.dirty_end = 0U;
    }

    void publish_dirty(std::span<const RowPageGroup> geometries) {
        std::size_t first = host_.size(), end = 0U, payload = 0U;
        for (std::size_t i = 0; i < groups_.size(); ++i) {
            const auto& group = groups_[i];
            if (group.dirty == no_dirty) continue;
            const auto offset = geometries[i].directory_offset;
            first = std::min(first, offset + group.dirty);
            end = std::max(end, offset + group.dirty_end);
            payload += group.dirty_end - group.dirty;
        }
        if (payload == 0U) return;
        const auto count = end - first;
        // The hole may include the rest of a long-context directory. Bound
        // extra traffic by the payload plus one small directory cache line.
        constexpr std::size_t padding_entries = 64U / sizeof(std::uintptr_t);
        if (count - payload > std::max(payload, padding_entries)) {
            for (std::size_t i = 0; i < groups_.size(); ++i) publish(groups_[i], geometries[i]);
            return;
        }
        upload_(std::span(host_).subspan(first, count), directory_.span().subspan(first, count));
        for (auto& group : groups_) {
            group.dirty = no_dirty;
            group.dirty_end = 0U;
        }
    }

    void detach(Group& group, const RowPageGroup& geometry, std::size_t old_count, unsigned slot, unsigned rows) {
        if (rows == 0U) return;
        const auto limit = std::min(old_count, std::size_t{1U + (slot + rows - 1U) / geometry.block_rows});
        for (std::size_t page = slot / geometry.block_rows; page < limit; ++page) {
            group.pages.write(page, [](const Page&) {});
            bind(group, geometry, page);
        }
    }

    const Plan& plan_;
    Upload upload_;
    Copy copy_;
    Buffer<std::uintptr_t> directory_;
    std::vector<std::uintptr_t> host_;
    const bool coalesce_uploads_;
    std::vector<Group> groups_;
    unsigned mapped_through_ = 0U;
    bool has_shared_pages_ = false;
};

// Storage binding for a resident lane. Buffer<T> allocates a typed span. Reset
// clears recurrent histories and renews the state frontier; append only reads
// KV rows visible from that frontier, so the old KV planes need no clear.
template <class T>
class NoMappedKvBuffer {
public:
    explicit NoMappedKvBuffer(std::size_t elements) {
        if (elements != 0U) throw std::invalid_argument("mapped KV storage is unavailable");
    }
    [[nodiscard]] std::span<T> span() const noexcept { return {}; }
};

template <class Plan, template <class> class Buffer, template <class> class HostBuffer = NoMappedKvBuffer>
class ResidentRowSlot {
public:
    using PageUpload = typename ResidentRowPages<Plan, Buffer>::Upload;
    using PageCopy = typename ResidentRowPages<Plan, Buffer>::Copy;
    using PageSnapshot = typename ResidentRowPages<Plan, Buffer>::Snapshot;

    explicit ResidentRowSlot(const Plan& plan, PageUpload upload = {}, PageCopy copy = {},
                             bool coalesce_page_uploads = false)
        : plan_(plan), keys_(plan.paged() ? 0U : cache_buffer_elements<std::uint16_t>(plan.kv_elements_per_plane())),
          values_(keys_.span().size()),
          host_keys_(cache_buffer_elements<std::uint16_t>(plan.host_kv_elements_per_plane())),
          host_values_(host_keys_.span().size()),
          histories_(cache_buffer_elements<float>(plan.convolution_elements())) {
        if (plan_.paged()) pages_.emplace(plan_, std::move(upload), std::move(copy), coalesce_page_uploads);
    }

    void release_pages() {
        if (!pages_) return;
        state_.reset();
        pages_->reset();
    }

    template <class Clear>
    void reset(Clear clear) {
        if (pages_) release_pages();
        else state_.reset();
        clear(histories_.span());
        state_.emplace(plan_, planes(), histories_.span());
        if (tape_rows_ != 0U) state_->bind_convolution_tape(tape_, tape_rows_);
    }

    [[nodiscard]] std::uint64_t retained_page_bytes(unsigned rows) const {
        return pages_ ? pages_->retained_bytes(rows) : 0U;
    }

    [[nodiscard]] PageSnapshot capture_pages(unsigned rows) { return pages_.value().capture(rows); }

    void restore_pages(const PageSnapshot& saved, unsigned rows) { pages_.value().restore(saved, rows); }

    // Reserve writable pages for a validated current or future append. Page
    // residency is separate from the logical frontier published by the state.
    void reserve_append_pages(KvAppendChunk chunk) {
        if (!pages_) return;
        const auto& live = state();
        if (live.staged() || live.poisoned() || chunk.first_position < live.committed())
            throw std::logic_error("invalid resident KV reservation frontier");
        if (!plan_.admits_sequence(chunk.first_position, chunk.rows))
            throw std::invalid_argument("resident KV reservation exceeds the session context");
        pages_->ensure(chunk.first_position, chunk.rows);
    }

    // The slot keeps the convolution tape across resets (RowAppendState::bind_convolution_tape). It may be
    // bound before the first reset: the size check then uses the plan, and reset hands the tape to the state.
    void bind_convolution_tape(std::span<float> tape, unsigned rows) {
        if (state_) state_->bind_convolution_tape(tape, rows);
        else if (!tape.empty() && rows != 0U && tape.size() / rows < plan_.convolution_row_elements())
            throw std::invalid_argument("incomplete resident convolution tape");
        tape_ = tape.empty() ? std::span<float>{} : tape;
        tape_rows_ = tape.empty() ? 0U : rows;
    }

    [[nodiscard]] std::uint64_t convolution_row_elements() const { return plan_.convolution_row_elements(); }
    [[nodiscard]] KvRowPlanes planes() {
        if (pages_) return pages_->planes();
        return {keys_.span(), values_.span(), host_keys_.span(), host_values_.span()};
    }
    [[nodiscard]] std::span<float> history() { return histories_.span(); }

    // The ring can overwrite live rows between capture and restore. Dense
    // planes only append. The persistent convolution histories are the
    // committed tapes; staged-append scratch is outside this image.
    template <class Region>
    void visit_checkpoint_regions(unsigned frontier, Region region) {
        const auto kv = planes();
        for (const auto visit : Plan::visits()) {
            const auto& layout = plan_.visit(visit);
            if (layout.kv.ring == 0U) continue;
            const auto spans = attn::cache_rows::checkpoint_spans(layout.kv, frontier, layout.window);
            for (unsigned part = 0; part < spans.count; ++part) {
                const auto [slot, rows] = spans.span[part];
                const auto words = layout.kv_row_words();
                const auto view = slice_kv_visit(plan_, visit, kv);
                for (const bool value : {false, true}) {
                    if (!view.host_pages) {
                        const auto plane = value ? kv.values : kv.keys;
                        region(std::as_writable_bytes(plane.subspan(
                            cache_buffer_elements<std::uint16_t>(layout.kv_offset + slot * words),
                            cache_buffer_elements<std::uint16_t>(rows * words))));
                        continue;
                    }
                    const auto stride = words * sizeof(std::uint16_t);
                    visit_page_regions(view.host_pages, static_cast<unsigned>(slot), rows, value, stride, region);
                }
            }
        }
        region(std::as_writable_bytes(history()));
    }
    [[nodiscard]] KvStore::RowAppendState<Plan>& state() {
        if (!state_) throw std::logic_error("resident slot has no active state");
        return *state_;
    }
    // The active state or nullptr (a slot never reset holds none): for identity tests that must not throw.
    [[nodiscard]] KvStore::RowAppendState<Plan>* active_state() noexcept { return state_ ? &*state_ : nullptr; }
    // The bound convolution tape or nullptr, with or without an active state (reset hands this tape to the state):
    // a slot directory published right after allocation (before the slot's first reset) reads it here.
    [[nodiscard]] const float* convolution_tape_data() const noexcept { return tape_rows_ != 0U ? tape_.data() : nullptr; }

private:
    Plan plan_;
    Buffer<std::uint16_t> keys_, values_;
    HostBuffer<std::uint16_t> host_keys_, host_values_;
    Buffer<float> histories_;
    std::optional<ResidentRowPages<Plan, Buffer>> pages_;
    std::optional<KvStore::RowAppendState<Plan>> state_;
    std::span<float> tape_;
    unsigned tape_rows_ = 0;
};

}  // namespace strix::session
