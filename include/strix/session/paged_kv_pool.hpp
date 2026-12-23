#pragma once
// 64-token block-tiled paged KV + index pool: byte layout, page allocation, slot page tables and budget.
//
// One physical page holds 64 consecutive positions of one slot for every sparse-attention layer:
//   64 tokens = 16 sparse compression blocks of 4 tokens = 4 tiles of 16 tokens.
// A layer image inside a page is, in this order:
//   K      [16 pblk][kv_heads][head_dim / 16][4 tok][16]   block-tiled: the 4 tokens of a block are adjacent per
//                                                          16-feature tile (element index: attn_core/paged_kv_block_tiled.hpp)
//   V      [16 pblk][kv_heads][head_dim][4 tok]            transposed: the 4 tokens of a block are adjacent per feature
//   scales [2 planes][kv_heads][64 tok] FP32               int8 form only, padded to the 1 KiB trailer quantum
//   index  [16 pblk][index_elements] BF16                  persistent pooled index key of each sealed 4-token block,
//                                                          padded to the 1 KiB trailer quantum
// Every region is a multiple of 1 KiB, so every layer image of a page starts on a 1 KiB boundary of the page.
// Forms (LayoutKind, each a versioned identity):
//   exact_bf16  kv-bf16-block64-v1   BF16 K, BF16 V. A permutation of the canonical BF16 rows: no bit changes.
//   fast_f16v   kv-f16v-block64-v1   BF16 K, FP16 V (the BF16 value converted once at the store).
//   turbo_int8  kv-int8-block64-v1   int8 K and V codes with one FP32 scale per (plane, kv head, token): the
//                                    kv-int8-tok-v1 row statements (strix/attn/kv_int8_token.hpp) on the BF16 row.
// The index trailer is BF16 in every form. The pool stores pooled keys; it does not form them: the pooled, normalised and
// rotated key of a block comes from the shared block pool of the indexer, once, when the block seals. Positions past the
// last sealed block (0 .. 3 tail tokens) have no trailer entry and are pooled by the scorer of the step.
//
// Reader rule (stale bytes). Pages are recycled between slots and stay mapped after truncate() without being cleared, so
// bytes outside the live range are arbitrary (another slot's rows, rolled-back draft rows, or memory never written; any
// bit pattern, NaN and Inf included):
//   rows     positions at or past length(slot) are not read. A reader of a partial block reads its first
//            length % 4 tokens only (VLoadHoist takes the token count).
//   trailer  entries at or past sealed_blocks(slot) are not read (trailer_readable()).
// A reader excludes such a row or entry by bounding or selecting, never by a zero weight: 0 x Inf is NaN, and a stale
// finite value adds a +0.0 term the incumbent reader does not add.
//
// This header is host bookkeeping and layout arithmetic only. The backend owns one arena of capacity_pages * page_bytes
// and mirrors the slot page tables; page p of layer l starts at p * page_bytes + l * layer_bytes.
//
// Allocation is lowest-free-id first. A solo session therefore owns pages 0, 1, 2, ... in position order and gets the
// same ids back after a rollback, so its readers can hoist one base pointer (contiguous()) instead of loading the table.
// With several slots a table load is one 32-bit read per 64 positions.
//
// Rollback of rejected draft rows is truncate(): the length and the sealed block count go back, the pages stay mapped
// (the next rows overwrite them). trim() returns the pages a shorter slot no longer needs. All calls are externally
// serialized; a failed reserve/append changes nothing.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <queue>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_PAGED_KV_HD __host__ __device__
#else
#define STRIX_PAGED_KV_HD
#endif

namespace strix::session::paged_kv {

inline constexpr std::uint32_t kPageShift = 6U;
inline constexpr std::uint32_t kPageTokens = 1U << kPageShift;        // 64
inline constexpr std::uint32_t kBlockTokens = 4U;                     // sparse compression block
inline constexpr std::uint32_t kPageBlocks = kPageTokens / kBlockTokens;  // 16
inline constexpr std::uint32_t kTileTokens = 16U;                     // matrix tile rows
inline constexpr std::uint32_t kPageTiles = kPageTokens / kTileTokens;    // 4
inline constexpr std::uint32_t kFeatureTile = 16U;                    // K features of one tile column group
inline constexpr std::uint32_t kTrailerQuantum = 1024U;
inline constexpr std::uint32_t kScaleBytes = 4U;                      // one FP32 scale per (plane, kv head, token)
inline constexpr std::uint32_t kNoPage = 0xffffffffU;
static_assert(kPageBlocks == 16U && kPageTiles == 4U);

enum class LayoutKind : std::uint32_t { exact_bf16 = 0, fast_f16v = 1, turbo_int8 = 2 };

[[nodiscard]] constexpr std::string_view identity(LayoutKind kind) noexcept {
    switch (kind) {
        case LayoutKind::exact_bf16: return "kv-bf16-block64-v1";
        case LayoutKind::fast_f16v: return "kv-f16v-block64-v1";
        case LayoutKind::turbo_int8: return "kv-int8-block64-v1";
    }
    return "";
}

// A form that stores exactly the canonical BF16 bits (the only form EXACT admits).
[[nodiscard]] constexpr bool bit_exact(LayoutKind kind) noexcept { return kind == LayoutKind::exact_bf16; }

struct Geometry {
    std::uint32_t layers = 0;          // sparse-attention layers that share one page
    std::uint32_t kv_heads = 0;
    std::uint32_t head_dim = 0;        // multiple of kFeatureTile
    std::uint32_t index_elements = 0;  // BF16 elements of one pooled index key (index kv heads x index width)
};

[[nodiscard]] STRIX_PAGED_KV_HD constexpr bool valid(const Geometry& g) noexcept {
    return g.layers != 0U && g.kv_heads != 0U && g.head_dim != 0U && g.head_dim % kFeatureTile == 0U &&
           g.index_elements != 0U;
}

// Byte layout of one layer image and of one page. Offsets are relative to the layer image.
struct Layout {
    LayoutKind kind = LayoutKind::exact_bf16;
    Geometry geometry{};
    std::uint32_t k_element_bytes = 0, v_element_bytes = 0;
    std::uint32_t k_offset = 0, k_bytes = 0;
    std::uint32_t v_offset = 0, v_bytes = 0;
    std::uint32_t scale_offset = 0, scale_bytes = 0;
    std::uint32_t index_offset = 0, index_bytes = 0;
    std::uint32_t layer_bytes = 0;
    std::uint64_t page_bytes = 0;

    [[nodiscard]] STRIX_PAGED_KV_HD constexpr std::uint64_t bytes_per_token() const noexcept {
        return page_bytes / kPageTokens;
    }
    // Arena byte offset of layer `layer` of physical page `page`.
    [[nodiscard]] STRIX_PAGED_KV_HD constexpr std::uint64_t layer_page_offset(std::uint32_t page,
        std::uint32_t layer) const noexcept {
        return std::uint64_t{page} * page_bytes + std::uint64_t{layer} * layer_bytes;
    }
};

[[nodiscard]] constexpr Layout make_layout(LayoutKind kind, const Geometry& g) {
    if (!valid(g)) throw std::invalid_argument("paged KV layout: geometry");
    const std::uint64_t elements = std::uint64_t{kPageTokens} * g.kv_heads * g.head_dim;
    const bool int8 = kind == LayoutKind::turbo_int8;
    const std::uint64_t element_bytes = int8 ? 1U : 2U;
    const auto quantum = [](std::uint64_t bytes) { return (bytes + kTrailerQuantum - 1U) / kTrailerQuantum * kTrailerQuantum; };
    const std::uint64_t scale_bytes = quantum(int8 ? std::uint64_t{2U} * g.kv_heads * kPageTokens * kScaleBytes : 0U);
    const std::uint64_t index_bytes = quantum(std::uint64_t{kPageBlocks} * g.index_elements * 2U);
    const std::uint64_t layer_bytes = 2U * elements * element_bytes + scale_bytes + index_bytes;
    if (layer_bytes > 0xffffffffULL) throw std::invalid_argument("paged KV layout: layer image exceeds 4 GiB");
    Layout l;
    l.kind = kind;
    l.geometry = g;
    l.k_element_bytes = l.v_element_bytes = static_cast<std::uint32_t>(element_bytes);
    l.k_offset = 0U;
    l.k_bytes = static_cast<std::uint32_t>(elements * element_bytes);
    l.v_offset = l.k_offset + l.k_bytes;
    l.v_bytes = l.k_bytes;
    l.scale_offset = l.v_offset + l.v_bytes;
    l.scale_bytes = static_cast<std::uint32_t>(scale_bytes);
    l.index_offset = l.scale_offset + l.scale_bytes;
    l.index_bytes = static_cast<std::uint32_t>(index_bytes);
    l.layer_bytes = static_cast<std::uint32_t>(layer_bytes);
    l.page_bytes = layer_bytes * g.layers;
    return l;
}

// Pages of `tokens` positions, for any 64-bit count (callers narrow after their own bound check).
[[nodiscard]] STRIX_PAGED_KV_HD constexpr std::uint64_t pages_for(std::uint64_t tokens) noexcept {
    return (tokens >> kPageShift) + ((tokens & (kPageTokens - 1U)) != 0U ? 1U : 0U);
}

// Lowest-free-id page allocator of one arena. Shared by every paged owner (KV pages here, token history pages of the
// paged lookup).
class PageFreeList {
public:
    explicit PageFreeList(std::uint32_t capacity) : live_(capacity, false), capacity_(capacity) {}

    [[nodiscard]] std::uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::uint32_t used() const noexcept { return used_; }
    [[nodiscard]] std::uint32_t free() const noexcept { return capacity_ - used_; }
    // One past the highest page id ever handed out: the arena prefix a backend has to have committed.
    [[nodiscard]] std::uint32_t high_water() const noexcept { return fresh_; }

    [[nodiscard]] std::uint32_t acquire() {
        std::uint32_t page = 0;
        if (!released_.empty()) {
            page = released_.top();  // always below fresh_
            released_.pop();
        } else if (fresh_ < capacity_) {
            page = fresh_++;
        } else {
            throw std::runtime_error("paged pool: no free page");
        }
        live_[page] = true;
        ++used_;
        return page;
    }
    void release(std::uint32_t page) {
        if (page >= fresh_ || !live_[page]) throw std::logic_error("paged pool: release of a page that is not live");
        live_[page] = false;
        --used_;
        released_.push(page);
    }

private:
    std::priority_queue<std::uint32_t, std::vector<std::uint32_t>, std::greater<>> released_;
    std::vector<bool> live_;
    std::uint32_t capacity_ = 0, fresh_ = 0, used_ = 0;
};

struct BlockRange {
    std::uint32_t first = 0, end = 0;  // 4-token block indices [first, end)
    [[nodiscard]] constexpr std::uint32_t count() const noexcept { return end - first; }
};

struct PoolConfig {
    Layout layout{};
    std::uint32_t capacity_pages = 0;
    std::uint32_t slots = 1;
    std::uint32_t max_slot_tokens = 1U << 20;  // page table bound of one slot (1 Mi positions: 16,384 entries, 64 KiB)
};

class PagedKvIndexPool {
public:
    explicit PagedKvIndexPool(const PoolConfig& config)
        : config_(config), free_(config.capacity_pages), slots_(config.slots), refs_(config.capacity_pages) {
        if (!valid(config.layout.geometry) || config.layout.page_bytes == 0U)
            throw std::invalid_argument("paged KV pool: layout");
        if (config.slots == 0U) throw std::invalid_argument("paged KV pool: no slots");
    }

    [[nodiscard]] const Layout& layout() const noexcept { return config_.layout; }
    [[nodiscard]] std::uint32_t slots() const noexcept { return config_.slots; }

    // ---- slot lifecycle -------------------------------------------------------------------------------------------
    void open(std::uint32_t slot) {
        auto& s = at(slot);
        if (s.open) throw std::logic_error("paged KV pool: slot already open");
        const auto epoch = s.epoch + 1U;
        s = Slot{};
        s.open = true;
        s.epoch = epoch;
    }
    [[nodiscard]] bool is_open(std::uint32_t slot) const { return at(slot).open; }

    [[nodiscard]] std::uint32_t refcount(std::uint32_t page) const { return refs_.at(page); }

    struct PrefixPages {
        std::vector<std::uint32_t> table;
        std::uint32_t length = 0;
        std::uint32_t sealed = 0;
    };

    // Retain a quiescent frontier's live pages by bumping their refcounts.
    // Every retained prefix must be released via release_prefix().
    [[nodiscard]] std::optional<PrefixPages> retain_prefix(std::uint32_t slot) {
        const auto& s = live(slot);
        if (s.sealed != s.length / kBlockTokens) return std::nullopt;
        PrefixPages out;
        out.table.assign(s.table.begin(), s.table.begin() + static_cast<std::ptrdiff_t>(pages_for(s.length)));
        out.length = s.length;
        out.sealed = s.sealed;
        for (const auto page : out.table) ++refs_[page];
        return out;
    }

    void release_prefix(std::span<const std::uint32_t> pages) noexcept {
        for (const auto page : pages) {
            if (page < refs_.size() && refs_[page] > 0U) drop(page);
        }
    }

    // Install a retained prefix into an open or closed slot, sharing its physical pages
    // without copying page bytes and dropping any previously mapped pages of `dst`.
    void install_prefix(std::uint32_t dst, const PrefixPages& prefix) {
        auto& to = at(dst);
        if (prefix.length > config_.max_slot_tokens ||
            prefix.table.size() != static_cast<std::size_t>(pages_for(prefix.length)) ||
            prefix.sealed != prefix.length / kBlockTokens)
            throw std::invalid_argument("paged KV pool: invalid prefix snapshot");
        for (const auto page : prefix.table) {
            if (page >= refs_.size() || refs_[page] == 0U)
                throw std::invalid_argument("paged KV pool: prefix page is not live");
        }
        std::vector<std::uint32_t> next(prefix.table.begin(), prefix.table.end());
        for (const auto page : next) ++refs_[page];
        for (const auto page : to.table) drop(page);
        to.table.swap(next);
        to.open = true;
        to.length = prefix.length;
        to.sealed = prefix.sealed;
        ++to.epoch;
    }

    // Fork a quiescent frontier into a closed or freshly opened slot. Require
    // complete blocks sealed so no shared trailer needs a subsequent store.
    [[nodiscard]] bool fork_prefix(std::uint32_t src, std::uint32_t dst) {
        const auto& from = live(src);
        auto& to = at(dst);
        if (src == dst || !to.table.empty() || from.sealed != from.length / kBlockTokens) return false;
        to.table.assign(from.table.begin(), from.table.begin() + static_cast<std::ptrdiff_t>(pages_for(from.length)));
        for (auto page : to.table) ++refs_[page];
        to.open = true;
        to.length = from.length;
        to.sealed = from.sealed;
        ++to.epoch;
        return true;
    }

    // Map pages for positions [0, tokens) without changing the length (sequential pre-reservation: a slot that
    // reserves its context up front keeps one contiguous run while other slots allocate). False, with nothing
    // changed, when the pool cannot supply the pages or the slot bound is exceeded.
    [[nodiscard]] bool reserve(std::uint32_t slot, std::uint64_t tokens) {
        auto& s = live(slot);
        if (tokens > config_.max_slot_tokens) return false;
        const auto want = static_cast<std::uint32_t>(pages_for(tokens));  // <= 2^26: max_slot_tokens is 32-bit
        if (want <= s.table.size()) return true;
        const auto extra = want - static_cast<std::uint32_t>(s.table.size());
        if (extra > free_.free()) return false;
        s.table.reserve(want);
        for (std::uint32_t i = 0; i < extra; ++i) s.table.push_back(allocate());
        ++s.epoch;
        peak_pages_ = std::max(peak_pages_, free_.used());
        return true;
    }

    // Writers must append before storing rows, then refresh the mirrored
    // table on epoch change. Copy the whole partial image (including trailers)
    // from old to fresh in arena order. reserve alone grants no write access.
    using CopyPage = std::function<bool(std::uint32_t old_page, std::uint32_t fresh_page)>;
    [[nodiscard]] bool append(std::uint32_t slot, std::uint32_t count, const CopyPage& copy = {}) {
        auto& s = live(slot);
        if (!count) return true;
        const auto length = std::uint64_t{s.length} + count;
        if (length > config_.max_slot_tokens) return false;
        const auto first = s.length >> kPageShift;
        const auto want = static_cast<std::size_t>(pages_for(length));
        const auto end = std::min(want, s.table.size());
        std::size_t needed = want - end;
        // A rollback can leave additional shared pages beyond the frontier.
        for (auto i = first; i < end; ++i) needed += refs_[s.table[i]] > 1;
        if (needed > free_.free()) return false;
        s.table.reserve(want);
        for (auto i = first; i < end; ++i) {
            const auto old = s.table[i];
            if (refs_[old] == 1) continue;
            const bool partial = i == first && s.length % kPageTokens != 0;
            if (partial && !copy) return false;
            const auto fresh = allocate();
            try {
                if (partial && !copy(old, fresh)) {
                    drop(fresh);
                    return false;
                }
            } catch (...) {
                drop(fresh);
                throw;
            }
            s.table[i] = fresh;
            drop(old);
            ++s.epoch;
        }
        while (s.table.size() < want) {
            s.table.push_back(allocate());
            ++s.epoch;
        }
        peak_pages_ = std::max(peak_pages_, free_.used());
        s.length = static_cast<std::uint32_t>(length);
        return true;
    }

    // Roll the slot back to `length` positions (rejected draft rows, or a shorter restored prefix). Pages stay
    // mapped; a block that is no longer complete loses its seal.
    void truncate(std::uint32_t slot, std::uint32_t length) {
        auto& s = live(slot);
        if (length > s.length) throw std::out_of_range("paged KV pool: truncate past the end");
        s.length = length;
        s.sealed = std::min(s.sealed, length / kBlockTokens);
    }

    // Release the mapped pages past the last position. Returns the number released.
    std::uint32_t trim(std::uint32_t slot) {
        auto& s = live(slot);
        const auto keep = static_cast<std::uint32_t>(pages_for(s.length));
        const auto released = static_cast<std::uint32_t>(s.table.size()) - keep;
        if (released == 0U) return 0U;
        for (auto i = s.table.size(); i > keep; --i) drop(s.table[i - 1U]);
        s.table.resize(keep);
        ++s.epoch;
        return released;
    }

    void close(std::uint32_t slot) {
        auto& s = live(slot);
        for (const auto page : s.table) drop(page);
        const auto epoch = s.epoch + 1U;
        s = Slot{};
        s.epoch = epoch;
    }

    // ---- pooled index sealing -------------------------------------------------------------------------------------
    // Complete blocks whose pooled key is not in the trailer yet: [sealed, length / 4).
    [[nodiscard]] BlockRange seal_pending(std::uint32_t slot) const {
        const auto& s = live(slot);
        return {s.sealed, s.length / kBlockTokens};
    }
    // The backend has written the pooled keys of blocks [sealed, end). Seals are sequential and never cover an
    // incomplete block; a caller that must not seal draft rows passes the committed block count.
    void seal(std::uint32_t slot, std::uint32_t end) {
        auto& s = live(slot);
        if (end < s.sealed || end > s.length / kBlockTokens) throw std::out_of_range("paged KV pool: seal range");
        s.sealed = end;
    }
    [[nodiscard]] std::uint32_t sealed_blocks(std::uint32_t slot) const { return live(slot).sealed; }
    // The reader rule of the trailer: only the entries of sealed blocks hold this slot's keys.
    [[nodiscard]] bool trailer_readable(std::uint32_t slot, std::uint32_t block) const { return block < live(slot).sealed; }
    // Positions the scorer of a step pools on the fly: [4 * sealed, length).
    [[nodiscard]] std::uint32_t unsealed_tokens(std::uint32_t slot) const {
        const auto& s = live(slot);
        return s.length - s.sealed * kBlockTokens;
    }

    // ---- addressing -----------------------------------------------------------------------------------------------
    [[nodiscard]] std::uint32_t length(std::uint32_t slot) const { return live(slot).length; }
    [[nodiscard]] std::span<const std::uint32_t> page_table(std::uint32_t slot) const { return live(slot).table; }
    // Changes whenever the slot's page table changes (open, reserve/append that maps pages, trim, close).
    [[nodiscard]] std::uint64_t table_epoch(std::uint32_t slot) const { return at(slot).epoch; }
    [[nodiscard]] std::uint32_t page_of(std::uint32_t slot, std::uint32_t position) const {
        const auto& s = live(slot);
        if ((position >> kPageShift) >= s.table.size()) throw std::out_of_range("paged KV pool: position not mapped");
        return s.table[position >> kPageShift];
    }
    // True when page_table[i] == page_table[0] + i for every mapped page (always for a solo session).
    [[nodiscard]] bool contiguous(std::uint32_t slot) const {
        const auto& t = live(slot).table;
        for (std::size_t i = 1; i < t.size(); ++i)
            if (t[i] != t[0] + i) return false;
        return true;
    }

    // ---- budget ---------------------------------------------------------------------------------------------------
    [[nodiscard]] std::uint32_t capacity_pages() const noexcept { return free_.capacity(); }
    [[nodiscard]] std::uint32_t used_pages() const noexcept { return free_.used(); }
    [[nodiscard]] std::uint32_t free_pages() const noexcept { return free_.free(); }
    [[nodiscard]] std::uint32_t peak_pages() const noexcept { return peak_pages_; }
    [[nodiscard]] std::uint32_t committed_pages() const noexcept { return free_.high_water(); }
    [[nodiscard]] std::uint32_t slot_pages(std::uint32_t slot) const {
        return static_cast<std::uint32_t>(at(slot).table.size());
    }
    [[nodiscard]] std::uint64_t capacity_bytes() const noexcept { return free_.capacity() * config_.layout.page_bytes; }
    [[nodiscard]] std::uint64_t used_bytes() const noexcept { return free_.used() * config_.layout.page_bytes; }
    [[nodiscard]] std::uint64_t slot_bytes(std::uint32_t slot) const { return slot_pages(slot) * config_.layout.page_bytes; }

private:
    struct Slot {
        std::vector<std::uint32_t> table;
        std::uint64_t epoch = 0;
        std::uint32_t length = 0, sealed = 0;
        bool open = false;
    };
    [[nodiscard]] Slot& at(std::uint32_t slot) {
        if (slot >= slots_.size()) throw std::out_of_range("paged KV pool: slot");
        return slots_[slot];
    }
    [[nodiscard]] const Slot& at(std::uint32_t slot) const {
        if (slot >= slots_.size()) throw std::out_of_range("paged KV pool: slot");
        return slots_[slot];
    }
    [[nodiscard]] Slot& live(std::uint32_t slot) {
        auto& s = at(slot);
        if (!s.open) throw std::logic_error("paged KV pool: slot is not open");
        return s;
    }
    [[nodiscard]] const Slot& live(std::uint32_t slot) const {
        const auto& s = at(slot);
        if (!s.open) throw std::logic_error("paged KV pool: slot is not open");
        return s;
    }

    std::uint32_t allocate() {
        const auto page = free_.acquire();
        refs_[page] = 1;
        return page;
    }
    void drop(std::uint32_t page) {
        if (--refs_[page] == 0) free_.release(page);
    }
    PoolConfig config_;
    PageFreeList free_;
    std::vector<Slot> slots_;
    std::vector<std::uint32_t> refs_;
    std::uint32_t peak_pages_ = 0;
};

// Admission arithmetic of a cohort. Every byte count other than the pool's own is an input (weights, the shared
// execution arena, persistent state): none is compiled in.
struct BudgetInput {
    std::uint64_t device_budget_bytes = 0;
    std::uint64_t fixed_bytes = 0;     // resident bytes that do not depend on the slot count
    std::uint64_t per_slot_bytes = 0;  // persistent state of one slot outside the pool (page table included)
    std::uint32_t slots = 0;
    std::uint64_t tokens_per_slot = 0;
};
struct BudgetPlan {
    std::uint64_t pages = 0;           // pages the cohort needs
    std::uint64_t pool_bytes = 0;
    std::uint64_t total_bytes = 0;
    std::uint64_t capacity_pages = 0;  // pages that fit in the budget beside the other bytes
    bool admitted = false;
};
namespace detail {
[[nodiscard]] constexpr std::uint64_t saturating_add(std::uint64_t a, std::uint64_t b) noexcept {
    return a > ~std::uint64_t{0} - b ? ~std::uint64_t{0} : a + b;
}
[[nodiscard]] constexpr std::uint64_t saturating_mul(std::uint64_t a, std::uint64_t b) noexcept {
    return a != 0U && b > ~std::uint64_t{0} / a ? ~std::uint64_t{0} : a * b;
}
}  // namespace detail
// Every product and sum saturates at 2^64 - 1, so no request, however large, wraps into an admitted plan.
[[nodiscard]] constexpr BudgetPlan plan_budget(const Layout& layout, const BudgetInput& in) noexcept {
    BudgetPlan plan;
    plan.pages = detail::saturating_mul(in.slots, pages_for(in.tokens_per_slot));
    plan.pool_bytes = detail::saturating_mul(plan.pages, layout.page_bytes);
    const auto other = detail::saturating_add(in.fixed_bytes, detail::saturating_mul(in.slots, in.per_slot_bytes));
    plan.total_bytes = detail::saturating_add(other, plan.pool_bytes);
    plan.capacity_pages = in.device_budget_bytes > other && layout.page_bytes != 0U
        ? (in.device_budget_bytes - other) / layout.page_bytes : 0U;
    plan.admitted = plan.pages <= plan.capacity_pages;
    return plan;
}

}  // namespace strix::session::paged_kv

#undef STRIX_PAGED_KV_HD
