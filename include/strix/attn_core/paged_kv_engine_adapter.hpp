#pragma once
// Engine binding of the 64-token block-tiled paged KV pool: one owner of the per-slot page lifecycle for every bound
// mode (strix/session/paged_kv_mode.hpp), over PagedKvIndexPool (exact_bf16, fast_f16v, turbo_int8) or
// HybridPagedKvPool (fast_hybrid_int8). It turns the calls of the session contract into the page work a backend has
// to run, in the order it has to run it. Host bookkeeping only; the statements and kernels of that work are
// src/attn_core/paged_kv_engine_exec.hpp.
//
// Session contract (strix/session/engine.hpp Frontier, strix/session/kv.hpp Hooks). Rows [0, committed) are committed
// model input; rows [committed, length) are the tentative rows of the step in flight (a prompt chunk being evaluated, or
// the anchor and draft rows of a verify window).
//
//   open(slot)               Hooks::initialize: an empty slot
//   append(slot, rows)       map pages for the next rows and return their positions. The backend stores the rows
//                            (always BF16 bits; a hybrid slot appends to BF16 pages only). Nothing is committed.
//   commit(slot, length)     the step is decided: rows at or past `length` were rejected and are dropped (the length
//                            and nothing else goes back), rows below it are committed. Returns the page work of the
//                            commit, to be run in this order on the slot's stream:
//                              1. demote  convert each page the recent window has moved past (hybrid)
//                              2. seal    write the pooled index keys of the blocks that completed, addressed with
//                                         view(slot) as it is after the commit
//                            The order is forced: the returned page table already names the int8 page of every
//                            demoted page, so a key of a block that completes and leaves the recent window in the same
//                            commit (a long prompt chunk) is written into the trailer of its int8 page, after the
//                            conversion has copied the trailer over. Only committed blocks are ever sealed and only
//                            committed pages are ever demoted, so a rejected draft never has anything to undo.
//   rollback(slot)           commit(slot, committed(slot)): every tentative row is dropped (a cancelled step)
//   rewind(slot, length)     Hooks::truncate below the committed length (a restored shorter prefix): the pages past
//                            the new end go back to the pool; a hybrid slot may return one promotion (a partial int8
//                            tail page becomes BF16) for the backend to run before the next append
//   truncate(slot, length)   Hooks::truncate for any length: rollback at or past the committed length, else rewind
//   close(slot)              Hooks::release: every page goes back
//
// A prompt chunk is append(chunk) + commit(length); a verify window is append(1 + drafts) + commit(consumed + kept).
// Readers follow the reader rule of the pool (rows at or past length and trailer entries at or past sealed_blocks are
// not read) and address a slot through view(): the page table, its epoch (a device mirror uploads the table again only
// when the epoch moved) and, for a hybrid slot, the demotion frontier.
//
// Capacity (provision()): the exact worst case of every slot at max_slot_tokens positions with at most step_tokens
// tentative rows, per arena. A pool of that size never refuses an append, a demotion or a promotion. An explicit
// smaller capacity is allowed (oversubscription): append() then returns no value with nothing changed, a demotion that
// finds no int8 page is deferred to a later commit (Commit::deferred), and a blocked rewind throws before it writes.
//
// All calls are externally serialized (the session's rule). install_session_hooks() chains the lifecycle onto an
// existing Hooks value without replacing what the engine already does there.
#include "strix/session/kv.hpp"
#include "strix/session/paged_kv_mode.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::attn_core::paged_kv_engine {

namespace pkv = strix::session::paged_kv;

struct Config {
    pkv::Geometry geometry{};
    pkv::ModePolicy policy{};               // a bound mode
    std::uint32_t slots = 1;
    std::uint32_t max_slot_tokens = 0;      // positions of one slot, tentative rows included
    std::uint32_t step_tokens = 0;          // most tentative rows of a slot (largest prompt chunk or verify window)
    std::uint32_t primary_capacity_pages = 0;  // 0: provision(); the uniform arena, or the BF16 arena of a hybrid
    std::uint32_t middle_capacity_pages = 0;   // 0: provision(); the int8 arena of a hybrid
};

// Pages and bytes of the two arenas a backend allocates. `middle` is zero for a uniform mode.
struct Provision {
    std::uint64_t primary_pages = 0, middle_pages = 0;
    std::uint64_t primary_bytes = 0, middle_bytes = 0;
    std::uint64_t exact_bytes = 0;  // the same cohort with every page exact_bf16
    [[nodiscard]] constexpr std::uint64_t bytes() const noexcept {
        return pkv::detail::saturating_add(primary_bytes, middle_bytes);
    }
};
[[nodiscard]] inline Provision provision(const Config& config) {
    if (!pkv::bound(config.policy.mode) || !pkv::valid(config.policy))
        throw std::invalid_argument("paged KV binding: no bound mode");
    using pkv::detail::saturating_mul;
    const std::uint64_t slot_pages = pkv::pages_for(config.max_slot_tokens);
    const auto exact = pkv::make_layout(pkv::LayoutKind::exact_bf16, config.geometry);
    Provision out;
    out.exact_bytes = saturating_mul(saturating_mul(config.slots, slot_pages), exact.page_bytes);
    if (pkv::hybrid(config.policy.mode)) {
        const auto layout = pkv::make_hybrid_layout(config.policy.hybrid, config.geometry);
        const auto slot = pkv::provision_pages(config.policy.hybrid, config.max_slot_tokens, config.step_tokens);
        out.primary_pages = saturating_mul(config.slots, slot.bf16);
        out.middle_pages = saturating_mul(config.slots, slot.int8);
        out.primary_bytes = saturating_mul(out.primary_pages, layout.bf16.page_bytes);
        out.middle_bytes = saturating_mul(out.middle_pages, layout.int8.page_bytes);
    } else {
        const auto layout = pkv::make_layout(pkv::uniform_kind(config.policy.mode), config.geometry);
        out.primary_pages = saturating_mul(config.slots, slot_pages);
        out.primary_bytes = saturating_mul(out.primary_pages, layout.page_bytes);
    }
    return out;
}

// Positions [first, first + count) of one slot.
struct Rows {
    std::uint32_t first = 0, count = 0;
    [[nodiscard]] constexpr std::uint32_t end() const noexcept { return first + count; }
};

// What a reader or a writer of one slot needs besides the arenas.
struct SlotView {
    std::span<const std::uint32_t> page_table;  // physical page of positions [64 i, 64 i + 64), in the arena of its kind
    std::uint64_t table_epoch = 0;
    std::uint32_t length = 0, committed = 0, sealed_blocks = 0;
    std::uint32_t demoted_end = 0;  // hybrid: the middle pages are [sink_pages, demoted_end); 0 for a uniform mode
};

// Page work of one commit: the demotions first, then the seal (header comment).
struct Commit {
    std::uint32_t rejected = 0;           // tentative rows dropped
    std::vector<pkv::PageMove> demotions; // hybrid: BF16 arena -> int8 arena, in this order
    std::uint32_t deferred = 0;           // hybrid: demotable pages left BF16 for want of an int8 page
    pkv::BlockRange seal{};               // blocks whose pooled keys the backend writes, through view(slot)
};
struct Rewind {
    std::uint32_t dropped = 0;                // positions dropped
    std::uint32_t released = 0;               // pages returned to the pool(s)
    std::optional<pkv::PageMove> promotion;   // hybrid: int8 arena -> BF16 arena, before the next append
    bool below_committed = false;             // false: a rollback of tentative rows (no page changed)
};

// Backend half of copy-on-write: copies a shared partial page image (including trailers) from old_page to fresh_page.
using CopyPage = pkv::PagedKvIndexPool::CopyPage;

class PagedKvEngineAdapter {
public:
    class PrefixSnapshot {
    public:
        PrefixSnapshot() = default;
        ~PrefixSnapshot() {
            if (auto pool = pool_.lock()) pool->release_prefix(prefix_.table);
        }
        PrefixSnapshot(const PrefixSnapshot&) = delete;
        PrefixSnapshot& operator=(const PrefixSnapshot&) = delete;
        PrefixSnapshot(PrefixSnapshot&& other) noexcept
            : pool_(std::move(other.pool_)), prefix_(std::move(other.prefix_)) {
            other.pool_.reset();
            other.prefix_ = {};
        }
        PrefixSnapshot& operator=(PrefixSnapshot&& other) noexcept {
            if (this != &other) {
                if (auto pool = pool_.lock()) pool->release_prefix(prefix_.table);
                pool_ = std::move(other.pool_);
                prefix_ = std::move(other.prefix_);
                other.pool_.reset();
                other.prefix_ = {};
            }
            return *this;
        }

        [[nodiscard]] std::uint32_t length() const noexcept { return prefix_.length; }
        [[nodiscard]] std::uint32_t sealed_blocks() const noexcept { return prefix_.sealed; }
        [[nodiscard]] std::span<const std::uint32_t> page_table() const noexcept { return prefix_.table; }

    private:
        PrefixSnapshot(std::weak_ptr<pkv::PagedKvIndexPool> pool, pkv::PagedKvIndexPool::PrefixPages prefix)
            : pool_(std::move(pool)), prefix_(std::move(prefix)) {}
        std::weak_ptr<pkv::PagedKvIndexPool> pool_;
        pkv::PagedKvIndexPool::PrefixPages prefix_;
        friend class PagedKvEngineAdapter;
    };

    explicit PagedKvEngineAdapter(const Config& config, CopyPage copy_page = {})
        : config_(config), copy_page_(std::move(copy_page)) {
        const Provision plan = provision(config);  // throws for an unbound mode
        const auto capacity = [](std::uint32_t explicit_pages, std::uint64_t planned) {
            if (explicit_pages != 0U) return explicit_pages;
            if (planned > 0xffffffffULL) throw std::invalid_argument("paged KV binding: more than 2^32 pages");
            return static_cast<std::uint32_t>(planned);
        };
        if (pkv::hybrid(config.policy.mode)) {
            hybrid_.emplace(pkv::HybridPoolConfig{pkv::make_hybrid_layout(config.policy.hybrid, config.geometry),
                capacity(config.primary_capacity_pages, plan.primary_pages),
                capacity(config.middle_capacity_pages, plan.middle_pages), config.slots, config.max_slot_tokens});
        } else {
            uniform_ = std::make_shared<pkv::PagedKvIndexPool>(
                pkv::PoolConfig{pkv::make_layout(pkv::uniform_kind(config.policy.mode), config.geometry),
                    capacity(config.primary_capacity_pages, plan.primary_pages), config.slots, config.max_slot_tokens});
            committed_.assign(config.slots, 0U);
        }
    }

    void set_copy_page(CopyPage copy_page) { copy_page_ = std::move(copy_page); }
    [[nodiscard]] bool copy_on_write_supported() const noexcept {
        return uniform_ != nullptr && static_cast<bool>(copy_page_);
    }

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] pkv::Mode mode() const noexcept { return config_.policy.mode; }
    [[nodiscard]] bool is_hybrid() const noexcept { return hybrid_.has_value(); }
    [[nodiscard]] bool bit_exact() const noexcept { return pkv::bit_exact(config_.policy.mode); }
    [[nodiscard]] std::string identity() const { return pkv::identity(config_.policy); }
    [[nodiscard]] std::uint32_t slots() const noexcept { return config_.slots; }

    // Layout of the uniform arena, or of the BF16 arena of a hybrid.
    [[nodiscard]] const pkv::Layout& primary_layout() const noexcept {
        return hybrid_ ? hybrid_->layout().bf16 : uniform_->layout();
    }
    // Both layouts and the policy of a hybrid (throws for a uniform mode).
    [[nodiscard]] const pkv::HybridLayout& hybrid_layout() const {
        if (!hybrid_) throw std::logic_error("paged KV binding: not a hybrid mode");
        return hybrid_->layout();
    }
    // Bytes of the two arenas the pools address (capacity, not use).
    [[nodiscard]] std::uint64_t primary_arena_bytes() const noexcept {
        return hybrid_ ? hybrid_->capacity_pages().bf16 * hybrid_->layout().bf16.page_bytes : uniform_->capacity_bytes();
    }
    [[nodiscard]] std::uint64_t middle_arena_bytes() const noexcept {
        return hybrid_ ? hybrid_->capacity_pages().int8 * hybrid_->layout().int8.page_bytes : 0U;
    }
    [[nodiscard]] std::uint64_t used_bytes() const noexcept { return hybrid_ ? hybrid_->used_bytes() : uniform_->used_bytes(); }

    // ---- lifecycle ------------------------------------------------------------------------------------------------
    void open(std::uint32_t slot) {
        if (hybrid_) hybrid_->open(slot);
        else {
            uniform_->open(slot);
            committed_[slot] = 0U;
        }
    }
    void close(std::uint32_t slot) {
        if (hybrid_) hybrid_->close(slot);
        else {
            uniform_->close(slot);
            committed_[slot] = 0U;
        }
    }
    [[nodiscard]] bool is_open(std::uint32_t slot) const { return hybrid_ ? hybrid_->is_open(slot) : uniform_->is_open(slot); }

    // Map pages for one whole context up front so a solo slot keeps one contiguous run (uniform modes only: a hybrid
    // slot would map its context in BF16). False, with nothing changed, when the pool cannot supply the pages.
    [[nodiscard]] bool reserve(std::uint32_t slot, std::uint64_t tokens) {
        return uniform_ ? uniform_->reserve(slot, tokens) : false;
    }

    // Share a quiescent uniform slot's committed pages into a closed or freshly opened slot (zero page copies).
    // Requires a CopyPage hook so subsequent appends detach shared partial tail pages on write.
    [[nodiscard]] bool fork_prefix(std::uint32_t src, std::uint32_t dst) {
        if (!copy_on_write_supported()) return false;
        if (length(src) != committed_[src]) return false;
        if (!uniform_->fork_prefix(src, dst)) return false;
        committed_[dst] = committed_[src];
        return true;
    }

    // Freeze a quiescent uniform slot's live pages into a refcounted PrefixSnapshot (zero page copies).
    [[nodiscard]] PrefixSnapshot capture_prefix(std::uint32_t slot) {
        if (!copy_on_write_supported())
            throw std::logic_error("paged KV binding: copy-on-write is not enabled");
        if (length(slot) != committed_[slot])
            throw std::logic_error("paged KV binding: cannot capture uncommitted tentative rows");
        auto prefix = uniform_->retain_prefix(slot);
        if (!prefix)
            throw std::logic_error("paged KV binding: cannot capture unsealed complete blocks");
        return PrefixSnapshot(uniform_, std::move(*prefix));
    }

    // Install a captured PrefixSnapshot into `slot`, sharing its physical pages (zero page copies).
    void install_prefix(std::uint32_t slot, const PrefixSnapshot& snapshot) {
        if (!copy_on_write_supported())
            throw std::logic_error("paged KV binding: copy-on-write is not enabled");
        const auto owner = snapshot.pool_.lock();
        if (!owner || owner.get() != uniform_.get())
            throw std::invalid_argument("paged KV binding: prefix snapshot belongs to another pool");
        uniform_->install_prefix(slot, snapshot.prefix_);
        committed_[slot] = snapshot.prefix_.length;
    }

    // The next `rows` tentative rows of the slot. No value, with nothing changed, when the pool cannot supply the
    // pages or the slot bound is exceeded.
    [[nodiscard]] std::optional<Rows> append(std::uint32_t slot, std::uint32_t rows, const CopyPage& copy = {}) {
        const std::uint32_t first = length(slot);
        if (hybrid_) {
            if (!hybrid_->append(slot, rows)) return std::nullopt;
        } else {
            const auto& effective_copy = copy ? copy : copy_page_;
            if (!uniform_->append(slot, rows, effective_copy)) return std::nullopt;
        }
        return Rows{first, rows};
    }

    [[nodiscard]] Commit commit(std::uint32_t slot, std::uint32_t new_length) {
        const std::uint32_t old_length = length(slot), old_committed = committed(slot);
        if (new_length < old_committed || new_length > old_length)
            throw std::out_of_range("paged KV binding: commit range");
        Commit out;
        out.rejected = old_length - new_length;
        if (hybrid_) {
            // At or past the committed length: no page changes kind or owner, so no promotion can come back.
            if (hybrid_->truncate(slot, new_length)) throw std::logic_error("paged KV binding: a rollback moved a page");
            hybrid_->commit(slot, new_length);
            while (const auto move = hybrid_->demote_next(slot)) out.demotions.push_back(*move);
            out.deferred = hybrid_->demote_pending(slot).count();
            out.seal = hybrid_->seal_pending(slot);
            hybrid_->seal(slot, out.seal.end);
        } else {
            uniform_->truncate(slot, new_length);
            committed_[slot] = new_length;
            out.seal = uniform_->seal_pending(slot);
            uniform_->seal(slot, out.seal.end);
        }
        return out;
    }
    // Drop every tentative row (a cancelled step). Never has page work.
    void rollback(std::uint32_t slot) { static_cast<void>(commit(slot, committed(slot))); }

    // True when rewind(slot, length) would throw for want of a BF16 page (hybrid, oversubscribed BF16 arena only).
    [[nodiscard]] bool rewind_blocked(std::uint32_t slot, std::uint32_t new_length) const {
        return hybrid_ && new_length < hybrid_->committed(slot) && hybrid_->promotion_blocked(slot, new_length);
    }
    // Keep the first `new_length` committed positions (new_length <= committed). Throws before the first write when the
    // length is out of range or the promotion is blocked.
    [[nodiscard]] Rewind rewind(std::uint32_t slot, std::uint32_t new_length) {
        if (new_length > committed(slot)) throw std::out_of_range("paged KV binding: rewind past the committed length");
        return truncate(slot, new_length);
    }
    // Hooks::truncate: any length up to the slot's length.
    [[nodiscard]] Rewind truncate(std::uint32_t slot, std::uint32_t new_length) {
        const std::uint32_t old_length = length(slot), old_committed = committed(slot);
        if (new_length > old_length) throw std::out_of_range("paged KV binding: truncate past the end");
        Rewind out;
        out.dropped = old_length - new_length;
        out.below_committed = new_length < old_committed;
        if (!out.below_committed) {
            // Tentative rows only: the pages stay mapped for the next rows.
            if (hybrid_) static_cast<void>(hybrid_->truncate(slot, new_length));
            else uniform_->truncate(slot, new_length);
            return out;
        }
        if (hybrid_) {
            const auto before = hybrid_->slot_pages(slot).total();
            out.promotion = hybrid_->truncate(slot, new_length);  // throws with nothing changed
            static_cast<void>(hybrid_->trim(slot));
            out.released = static_cast<std::uint32_t>(before - hybrid_->slot_pages(slot).total());
        } else {
            uniform_->truncate(slot, new_length);
            committed_[slot] = new_length;
            out.released = uniform_->trim(slot);
        }
        return out;
    }

    // ---- state ----------------------------------------------------------------------------------------------------
    [[nodiscard]] std::uint32_t length(std::uint32_t slot) const { return hybrid_ ? hybrid_->length(slot) : uniform_->length(slot); }
    [[nodiscard]] std::uint32_t committed(std::uint32_t slot) const {
        if (hybrid_) return hybrid_->committed(slot);
        static_cast<void>(uniform_->length(slot));  // throws for a closed slot
        return committed_[slot];
    }
    [[nodiscard]] std::uint32_t tentative(std::uint32_t slot) const { return length(slot) - committed(slot); }
    [[nodiscard]] SlotView view(std::uint32_t slot) const {
        if (hybrid_)
            return {hybrid_->page_table(slot), hybrid_->table_epoch(slot), hybrid_->length(slot), hybrid_->committed(slot),
                    hybrid_->sealed_blocks(slot), hybrid_->demoted_end(slot)};
        return {uniform_->page_table(slot), uniform_->table_epoch(slot), uniform_->length(slot), committed_[slot],
                uniform_->sealed_blocks(slot), 0U};
    }
    // Layout kind of the page that holds `position` (mapped positions only).
    [[nodiscard]] pkv::LayoutKind kind_of(std::uint32_t slot, std::uint32_t position) const {
        return hybrid_ ? hybrid_->kind_of(slot, position) : uniform_->layout().kind;
    }
    // Rows the scorer of a step pools on the fly: positions [4 * sealed_blocks, length).
    [[nodiscard]] std::uint32_t unsealed_tokens(std::uint32_t slot) const {
        return hybrid_ ? hybrid_->unsealed_tokens(slot) : uniform_->unsealed_tokens(slot);
    }
    // One base pointer serves the slot's pages (a solo session; for a hybrid, its middle run).
    [[nodiscard]] bool contiguous(std::uint32_t slot) const {
        return hybrid_ ? hybrid_->middle_contiguous(slot) : uniform_->contiguous(slot);
    }
    [[nodiscard]] const pkv::PagedKvIndexPool* uniform_pool() const noexcept { return uniform_.get(); }
    [[nodiscard]] const pkv::HybridPagedKvPool* hybrid_pool() const noexcept { return hybrid_ ? &*hybrid_ : nullptr; }

private:
    Config config_;
    CopyPage copy_page_;
    std::shared_ptr<pkv::PagedKvIndexPool> uniform_;
    std::optional<pkv::HybridPagedKvPool> hybrid_;
    std::vector<std::uint32_t> committed_;  // uniform pool: the pool itself has no committed length
};

// Backend half of a session truncate: runs the promotion of `rewind` (if any) for `slot`.
using RewindSink = std::function<void(std::uint32_t slot, const Rewind& rewind)>;

// Chain the adapter's slot lifecycle onto `hooks` for rank `rank` of the store: what the engine already does in each
// hook still runs (first for initialize / reset / truncate, last for release). The adapter and the sink must outlive
// the hooks. A truncate past 2^32 - 1 positions is refused before any work. When a CopyPage hook is supplied (either
// on `adapter` or via `copy_page`) for a uniform pool, enables real prefix KV copy-on-write (`copy_on_write_supported`
// and `fork_rank`) without eager prefix duplication.
inline void install_session_hooks(session::Hooks& hooks, PagedKvEngineAdapter& adapter, std::uint32_t rank,
    RewindSink sink = {}, CopyPage copy_page = {}) {
    if (copy_page) adapter.set_copy_page(std::move(copy_page));
    hooks.initialize = [&adapter, prior = std::move(hooks.initialize)](session::KvHandle handle) {
        if (prior) prior(handle);
        adapter.open(handle.slot);
    };
    hooks.reset = [&adapter, prior = std::move(hooks.reset)](session::KvHandle handle) {
        if (prior) prior(handle);
        if (adapter.is_open(handle.slot)) adapter.close(handle.slot);
        adapter.open(handle.slot);
    };
    hooks.release = [&adapter, prior = std::move(hooks.release)](session::KvHandle handle) {
        if (handle.slot < adapter.slots() && adapter.is_open(handle.slot)) adapter.close(handle.slot);  // safe after a partial initialize
        if (prior) prior(handle);
    };
    hooks.truncate = [&adapter, rank, sink = std::move(sink), prior = std::move(hooks.truncate)](
                         session::KvHandle handle, std::uint32_t hook_rank, std::uint64_t length) {
        if (length > 0xffffffffULL) throw std::out_of_range("paged KV binding: truncate length");
        if (prior) prior(handle, hook_rank, length);
        if (hook_rank != rank) return;
        const Rewind rewind = adapter.truncate(handle.slot, static_cast<std::uint32_t>(length));
        if (sink) sink(handle.slot, rewind);
    };
    if (!adapter.copy_on_write_supported()) return;

    struct PagedCowRankState {
        session::RankState inner;
        PagedKvEngineAdapter::PrefixSnapshot kv;
    };

    hooks.copy_on_write_supported = true;
    hooks.capture = [&adapter, rank, prior = std::move(hooks.capture)](
                        session::KvHandle handle, std::uint32_t hook_rank) -> session::RankState {
        session::RankState inner = prior ? prior(handle, hook_rank) : session::RankState{};
        if (hook_rank != rank) return inner;
        auto wrapped = std::make_shared<PagedCowRankState>(
            PagedCowRankState{std::move(inner), adapter.capture_prefix(handle.slot)});
        const std::uint64_t kv_bytes =
            static_cast<std::uint64_t>(wrapped->kv.page_table().size()) * adapter.primary_layout().page_bytes;
        if (wrapped->inner.bytes > UINT64_MAX - kv_bytes)
            throw std::overflow_error("paged KV binding: captured byte count overflow");
        const std::uint64_t total_bytes = wrapped->inner.bytes + kv_bytes;
        return session::RankState{std::move(wrapped), total_bytes};
    };

    auto shared_prior_restore = hooks.restore
        ? std::make_shared<std::function<void(session::KvHandle, std::uint32_t, const session::RankState&)>>(
              std::move(hooks.restore))
        : nullptr;
    hooks.restore = [&adapter, rank, prior = shared_prior_restore](
                        session::KvHandle handle, std::uint32_t hook_rank, const session::RankState& state) {
        if (hook_rank != rank) {
            if (prior) (*prior)(handle, hook_rank, state);
            return;
        }
        const auto* wrapped = static_cast<const PagedCowRankState*>(state.owner.get());
        if (!wrapped) throw std::invalid_argument("paged KV binding: null snapshot rank state");
        if (prior) (*prior)(handle, hook_rank, wrapped->inner);
        adapter.install_prefix(handle.slot, wrapped->kv);
    };
    hooks.fork_rank = [&adapter, rank, prior_fork = std::move(hooks.fork_rank),
                       prior_restore = std::move(shared_prior_restore)](
                          session::KvHandle handle, std::uint32_t hook_rank, const session::RankState& state) {
        if (hook_rank != rank) {
            if (prior_fork) prior_fork(handle, hook_rank, state);
            else if (prior_restore) (*prior_restore)(handle, hook_rank, state);
            return;
        }
        const auto* wrapped = static_cast<const PagedCowRankState*>(state.owner.get());
        if (!wrapped) throw std::invalid_argument("paged KV binding: null snapshot rank state");
        if (prior_fork) prior_fork(handle, hook_rank, wrapped->inner);
        else if (prior_restore) (*prior_restore)(handle, hook_rank, wrapped->inner);
        adapter.install_prefix(handle.slot, wrapped->kv);
    };
}

}  // namespace strix::attn_core::paged_kv_engine
