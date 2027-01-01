// Shared KV home of a cohort (strix/serve/cohort_lane_store.hpp).
#include "strix/serve/cohort_lane_store.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/lane_state_file.hpp"
#include "strix/session/checkpoint_io.hpp"
#include "strix/session/state_image.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

namespace strix::serve {
namespace {

constexpr std::size_t kGenerationChars = 16;
constexpr std::string_view kRootDirPrefix = "root-";
constexpr std::size_t kMaxPendingDiskSaves = 16;
constexpr std::uint64_t kMaxPendingDiskSaveBytes = 512ULL << 20;

std::uint64_t snapshot_pending_bytes(const session::PrefixSnapshot& snap) noexcept {
    const std::uint64_t token_bytes =
        static_cast<std::uint64_t>(snap.state.tokens.size()) * sizeof(std::uint32_t);
    return snap.state.bytes <= UINT64_MAX - token_bytes ? snap.state.bytes + token_bytes : UINT64_MAX;
}

std::string hex64(std::uint64_t value) {
    char hex[kGenerationChars + 1U];
    std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(value));
    return std::string(hex, kGenerationChars);
}

std::uint64_t prefix_token_digest(const session::Identity& id, std::span<const std::uint32_t> tokens) noexcept {
    std::uint64_t h = session::state_image::fnv64(std::as_bytes(std::span(id.model.data(), id.model.size())));
    h = session::state_image::fnv64(std::as_bytes(std::span(id.profile.data(), id.profile.size())), h);
    h = session::state_image::fnv64(std::as_bytes(std::span(id.state_format.data(), id.state_format.size())), h);
    const auto ranks = id.ranks;
    h = session::state_image::fnv64(std::as_bytes(std::span(&ranks, 1U)), h);
    const std::uint64_t n = tokens.size();
    h = session::state_image::fnv64(std::as_bytes(std::span(&n, 1U)), h);
    if (!tokens.empty()) h = session::state_image::fnv64(std::as_bytes(tokens), h);
    return h != 0U ? h : 1U;
}

session::Identity prompt_identity(const session::Identity& base, std::string_view variant) {
    auto result = base;
    if (!variant.empty()) {
        result.profile += '/';
        result.profile += variant;
    }
    return result;
}

void attach_route_chains(session::PrefixSnapshot& snap, const CohortRequest& request) {
    snap.route_chains = request.prefix_route_chains;
    snap.route_chains_tracked = request.prefix_route_chains_tracked;
}

std::string root_contract_key(const session::Identity& id, std::uint64_t fixed_prefill_row_bytes,
                              std::uint64_t align, std::string_view cache_template,
                              const session::PromptLeafKey* leaf_key = nullptr) {
    std::string key = id.model + "|" + id.profile + "|" + id.state_format + "|" + std::to_string(id.ranks) + "|" +
                      std::to_string(fixed_prefill_row_bytes) + "|" + std::to_string(align) + "|" +
                      std::string(cache_template);
    if (leaf_key) {
        const auto append_lp = [&](std::string_view field) {
            key += "|";
            key += std::to_string(field.size());
            key += ":";
            key.append(field.data(), field.size());
        };
        key += "|leaf-v1";
        append_lp(leaf_key->scope);
        append_lp(leaf_key->template_id);
        append_lp(leaf_key->topology);
        append_lp(leaf_key->producer);
        key += "|" + std::to_string(leaf_key->generation) + "|" + std::to_string(leaf_key->route);
    }
    return key;
}

std::string root_prefix_hash(std::string_view contract_key, std::span<const std::uint32_t> tokens) {
    std::uint64_t h = session::state_image::fnv64(std::as_bytes(std::span(contract_key.data(), contract_key.size())));
    std::byte len_bytes[8];
    const std::uint64_t n = tokens.size();
    for (unsigned i = 0; i < 8U; ++i) len_bytes[i] = static_cast<std::byte>((n >> (8U * i)) & 0xFFU);
    h = session::state_image::fnv64(len_bytes, h);
    for (const std::uint32_t tok : tokens) {
        std::byte t[4];
        for (unsigned i = 0; i < 4U; ++i) t[i] = static_cast<std::byte>((tok >> (8U * i)) & 0xFFU);
        h = session::state_image::fnv64(t, h);
    }
    return hex64(h);
}

std::shared_ptr<const session::PrefixSnapshot> exact_cached_prefix(
    const session::PrefixCache& cache, const session::Identity& identity,
    std::span<const std::uint32_t> tokens) {
    if (tokens.empty()) return {};
    std::vector<std::uint32_t> probe;
    probe.reserve(tokens.size() + 1U);
    probe.insert(probe.end(), tokens.begin(), tokens.end());
    probe.push_back(0U);
    auto found = cache.lookup(probe, identity, nullptr);
    if (found && found->state.tokens.size() == tokens.size() &&
        std::ranges::equal(found->state.tokens, tokens)) {
        return found;
    }
    return {};
}

session::Policy home_policy(session::Policy policy) {
    // Ordinary lookups always leave a suffix. Only a separate, sealed leaf
    // can supply the last row without another forward.
    policy.leave_one_token = true;
    return policy;
}

// Fixed positional images charge exactly the rows in the image. Never exceed
// the declared cap, including for a corrupt on-disk token count.
std::uint64_t turn_bound(const CohortRetention& retention, const CohortTurn& turn, std::uint64_t rows) {
    const auto width = retention.fixed_prefill_row_bytes;
    if (!width) return turn.max_state_bytes;
    return rows <= turn.max_state_bytes / width ? rows * width : 0U;
}

CohortRetention checked(CohortBackend& backend, CohortRetention retention) {
    if (!retention.identity.known()) throw std::invalid_argument("cohort retention: the state identity is unknown");
    if (retention.identity.ranks != 1U) throw std::invalid_argument("cohort retention: one rank set per cohort");
    if ((retention.resident == CohortRetention::Resident::disabled || retention.policy.completed_turns) &&
        !backend.lane_state_supported())
        throw std::invalid_argument("cohort retention: the backend has no lane state (CohortBackend::capture_lane)");
    return retention;
}

} // namespace

CohortLaneStore::CohortLaneStore(CohortBackend& backend, CohortRetention retention)
    : backend_(backend), retention_(checked(backend, std::move(retention))),
      lane_leaf_key_(backend.lanes()),
      lane_handle_(backend.lanes()), slot_lane_(backend.lanes(), UINT32_MAX),
      resident_(backend.lanes()), leaf_retained_(backend.lanes()),
      store_(backend.lanes(), 1U, hooks()), cache_(home_policy(retention_.policy), retention_.owner) {
    cache_.set_eviction_observer(
        [this](std::span<const std::shared_ptr<const PrefixCacheCheckpoint>> victims, bool explicit_remove) {
            on_cache_evictions(victims, explicit_remove);
        });
    constexpr std::uint64_t kDefaultDiskRootMaxMb = 4096U;
    if (strix::envcfg::strict_flag("STRIX_SERVE_DISK_ROOT_CACHE", false)) {
        std::string dir = retention_.disk_root_dir;
        if (dir.empty()) {
            if (const char* env_dir = strix::envcfg::text("STRIX_SERVE_DISK_ROOT_DIR"); env_dir && env_dir[0] != '\0')
                dir = env_dir;
        }
        if (!dir.empty() && prompt_mode() && backend_.lane_state_files()) {
            const auto env_max_mb = strix::envcfg::number<std::uint64_t>(
                "STRIX_SERVE_DISK_ROOT_MAX_MB", kDefaultDiskRootMaxMb, 1U, UINT64_MAX >> 20U);
            disk_root_max_bytes_ = retention_.disk_root_max_bytes != 0U
                ? retention_.disk_root_max_bytes
                : (env_max_mb << 20U);
            disk_root_max_pending_bytes_ = retention_.disk_root_max_pending_bytes != 0U
                ? retention_.disk_root_max_pending_bytes
                : (retention_.policy.max_bytes != 0U
                       ? std::min<std::uint64_t>(kMaxPendingDiskSaveBytes, retention_.policy.max_bytes)
                       : kMaxPendingDiskSaveBytes);
            disk_root_dir_ = std::move(dir);
            disk_root_enabled_ = true;
            disk_root_async_ = backend_.lane_state_files_async_safe();
        }
    }
}

CohortLaneStore::~CohortLaneStore() {
    cache_.set_eviction_observer({});
    stop_disk_writer();
    for (std::uint32_t lane = 0; lane < lane_handle_.size(); ++lane) release(lane);
}

session::Hooks CohortLaneStore::hooks() {
    session::Hooks h;
    // Physical lane lifetime is the decoder's (CohortBackend::release); a lease only names the lane's state.
    h.initialize = h.reset = h.release = [](session::KvHandle) {};
    h.view = [this](session::KvHandle handle, std::uint32_t) {
        return backend_.capture_lane(lane_of(handle), capture_rows_, CohortBackend::LaneStatePurpose::view);
    };
    h.capture = [this](session::KvHandle handle, std::uint32_t) {
        return backend_.capture_lane(lane_of(handle), capture_rows_, CohortBackend::LaneStatePurpose::resume);
    };
    h.capture_prompt = [this](session::KvHandle handle, std::uint32_t) {
        return backend_.capture_lane(lane_of(handle), capture_rows_, CohortBackend::LaneStatePurpose::prompt);
    };
    h.restore = [this](session::KvHandle handle, std::uint32_t, const session::RankState& state) {
        if (!backend_.restore_lane(lane_of(handle), state, restore_rows_))
            throw std::runtime_error("cohort lane restore declined");
    };
    h.restore_prompt = [this](session::KvHandle handle, std::span<const session::RankState> ranks) {
        return ranks.size() == 1U && backend_.restore_lane(lane_of(handle), ranks.front(), restore_rows_);
    };
    h.truncate = [](session::KvHandle, std::uint32_t, std::uint64_t) {
        throw std::invalid_argument("cohort lane truncate is unavailable");
    };
    return h;
}

bool CohortLaneStore::prompt_mode() const noexcept {
    const auto& p = retention_.policy;
    return retention_.resident == CohortRetention::Resident::disabled && p.enabled &&
           (!p.completed_turns || retention_.prefixes_with_turns) &&
           p.max_entries != 0U && (p.max_bytes != 0U || p.retain_one_oversize);
}

bool CohortLaneStore::turn_mode() const noexcept { return cache_.turns_enabled(); }

bool CohortLaneStore::resident_mode(const CohortRequest& request) const noexcept {
    return retention_.policy.enabled && retention_.resident != CohortRetention::Resident::disabled && !request.turn;
}

std::uint64_t CohortLaneStore::resident_prefix_rows(std::uint32_t lane, const CohortRequest& request) const noexcept {
    if (lane >= resident_.size() || !resident_mode(request) || !request.reuse ||
        resident_[lane].prompt_rows == 0U || request.prompt.size() < 2U)
        return 0;
    return std::min<std::uint64_t>(request.prompt.size() - 1U,
                                  backend_.resident_prefix_rows(lane, request.prompt, request.traits));
}

std::uint64_t CohortLaneStore::restored_reply_rows(std::uint32_t lane) const noexcept {
    return lane < resident_.size() ? resident_[lane].restored_reply : 0U;
}

std::uint64_t CohortLaneStore::aligned_capture_boundary(const CohortRequest& request,
                                                        std::uint64_t prompt_start) const noexcept {
    if (!request.retain || request.turn || request.prompt_scores || !prompt_mode() || !retention_.policy.store ||
        retention_.fixed_prefill_row_bytes != 0U)
        return 0U;
    const std::uint64_t suffix = backend_.prefill_emits_first() ? 0U : 1U;
    if (request.prompt.size() <= suffix) return 0U;
    const std::uint64_t prompt_rows = request.prompt.size() - suffix;
    const auto align = std::max<std::uint64_t>(backend_.lane_restore_alignment(), 1U);
    if (align <= 1U || prompt_rows % align == 0U) return 0U;
    const auto rows = CohortPrefillPrefix::aligned(prompt_rows, align);
    return rows > prompt_start ? rows : 0U;
}

void CohortLaneStore::forget_resident(std::uint32_t lane) noexcept {
    if (lane < resident_.size()) {
        const auto prev = std::exchange(resident_[lane], {});
        if (prev.prompt_rows != 0U) {
            record_resident_eviction(prev.route_chains, prev.route_chains_tracked, prev.token_digest);
        } else if (prev.active_prev) {
            record_resident_eviction(prev.active_prev->route_chains,
                                     prev.active_prev->route_chains_tracked,
                                     prev.active_prev->token_digest);
        }
    }
}

std::uint32_t CohortLaneStore::lane_of(session::KvHandle handle) const {
    if (handle.slot >= slot_lane_.size() || slot_lane_[handle.slot] == UINT32_MAX)
        throw std::logic_error("cohort lane store: a lease without its lane");
    return slot_lane_[handle.slot];
}

session::KvHandle CohortLaneStore::handle_of(std::uint32_t lane) const {
    if (lane >= lane_handle_.size() || !lane_handle_[lane].valid())
        throw std::invalid_argument("cohort lane store: the lane holds no request");
    return lane_handle_[lane];
}

void CohortLaneStore::release(std::uint32_t lane) noexcept {
    if (lane < lane_leaf_key_.size()) lane_leaf_key_[lane].reset();
    if (lane >= lane_handle_.size() || !lane_handle_[lane].valid()) return;
    const auto handle = lane_handle_[lane];
    try { store_.release(handle); } catch (...) {}  // the hooks hold no physical state: nothing can leak
    slot_lane_[handle.slot] = UINT32_MAX;
    lane_handle_[lane] = {};
}

std::uint64_t CohortLaneStore::admit(std::uint32_t lane, const CohortRequest& request) {
    return admit_impl(lane, request, nullptr, nullptr);
}

std::uint64_t CohortLaneStore::admit_with_leaf(std::uint32_t lane, const CohortRequest& request,
        const session::PromptLeafKey& key, std::shared_ptr<const session::PromptLeaf>& leaf) {
    leaf.reset();
    return admit_impl(lane, request, &key, &leaf);
}

std::uint64_t CohortLaneStore::admit_impl(std::uint32_t lane, const CohortRequest& request,
        const session::PromptLeafKey* key, std::shared_ptr<const session::PromptLeaf>* leaf) {
    if (lane >= lane_handle_.size()) throw std::out_of_range("cohort lane store: lane out of range");
    release(lane);  // a lane is fresh at admission: a lease left by an unretired request ends here
    if (key) lane_leaf_key_[lane] = *key;
    const auto handle = store_.acquire();
    slot_lane_[handle.slot] = lane;
    lane_handle_[lane] = handle;
    const auto& prompt = request.prompt;
    leaf_retained_[lane] = 0;
    const auto candidate = resident_prefix_rows(lane, request);
    const auto prev_resident = std::exchange(resident_[lane], {});
    const auto retained_prompt = prev_resident.prompt_rows;
    const auto notify_resident_overwritten = [&] {
        if (prev_resident.prompt_rows != 0U) {
            record_resident_eviction(prev_resident.route_chains, prev_resident.route_chains_tracked,
                                     prev_resident.token_digest);
        } else if (prev_resident.active_prev) {
            record_resident_eviction(prev_resident.active_prev->route_chains,
                                     prev_resident.active_prev->route_chains_tracked,
                                     prev_resident.active_prev->token_digest);
        }
    };
    if (!request.reuse || request.prompt_scores || prompt.empty()) {
        notify_resident_overwritten();
        return 0;
    }
    // Only ordinary in-memory prompt snapshots support per-request arithmetic.
    std::optional<session::Identity> variant;
    if (!request.turn && !request.prefill_variant.empty())
        variant = prompt_identity(retention_.identity, request.prefill_variant);
    const auto& identity = variant ? *variant : retention_.identity;
    if (key && !request.turn && prompt_mode()) {
        auto hit = cache_.lookup_leaf(prompt, identity, *key);
        if (hit && cache_.leaf_current(hit, prompt, identity, *key)) {
            restore_rows_ = prompt.size();
            try {
                // restore_prompt checks store provenance and installs every
                // rank or none. Alias the ledger lease until first selection.
                if (store_.restore_prompt(handle, hit->state)) {
                    notify_resident_overwritten();
                    *leaf = std::shared_ptr<const session::PromptLeaf>(hit, hit->leaf.get());
                    leaf_retained_[lane] = 1;
                    ++stats_.leaf_hits;
                    ++stats_.hits;
                    stats_.restored_rows += restore_rows_;
                    return restore_rows_;
                }
                ++stats_.restore_declined;
            } catch (...) {
                notify_resident_overwritten();
                ++stats_.restore_failed;
                throw;
            }
        }
    }
    if (prompt.size() < 2U) {
        notify_resident_overwritten();
        return 0;
    }
    if (resident_mode(request)) {
        std::uint64_t rows = 0;
        try {
            if (candidate) rows = backend_.restore(lane, prompt);
        } catch (...) {
            notify_resident_overwritten();
            ++stats_.restore_failed;
            throw;
        }
        if (rows > candidate) {
            notify_resident_overwritten();
            throw std::logic_error("cohort resident restore exceeded its certified prefix");
        }
        if (rows == 0U) {
            notify_resident_overwritten();
            ++stats_.misses;
            if (candidate) ++stats_.restore_declined;
            return 0;
        }
        try {
            store_.reserve_consumed(handle, rows);
            store_.append_consumed(handle, std::span(prompt).first(static_cast<std::size_t>(rows)));
        } catch (...) {
            notify_resident_overwritten();
            throw;
        }
        ++stats_.hits;
        ++stats_.resident_hits;
        stats_.restored_rows += rows;
        if (rows > retained_prompt) {
            resident_[lane].restored_reply = rows - retained_prompt;
            ++stats_.resident_reply_hits;
            stats_.resident_reply_rows += rows - retained_prompt;
        }
        if (prev_resident.prompt_rows != 0U) {
            resident_[lane].active_prev = ResidentEvictionRecord{
                .prompt_rows = prev_resident.prompt_rows,
                .restored_rows = rows,
                .route_chains = prev_resident.route_chains,
                .route_chains_tracked = prev_resident.route_chains_tracked,
                .token_digest = prev_resident.token_digest,
            };
        } else if (prev_resident.active_prev) {
            notify_resident_overwritten();
        }
        return rows;
    } else {
        notify_resident_overwritten();
    }
    std::shared_ptr<const session::PrefixSnapshot> hit;
    const bool turn = static_cast<bool>(request.turn);
    std::uint64_t rows = 0;
    std::string disk_root_hash;
    bool loaded_from_disk = false;
    if (turn && turn_mode() && request.turn->metadata.known()) {
        const auto align = std::max<std::uint64_t>(backend_.lane_restore_alignment(), 1U);
        if (!retention_.fixed_prefill_row_bytes) {
            hit = cache_.lookup_turn(prompt, identity, request.turn->metadata);
            if (hit && hit->state.tokens.size() % align != 0U) hit = {};
            if (hit) rows = hit->state.tokens.size();
        }
        if (!hit && (retention_.fixed_prefill_row_bytes || backend_.decode_rows_reusable())) {
            // A re-rendered turn can share only a prefix. A fixed positional
            // image may include a matching reply that was never prefilled.
            auto [partial, shared] = cache_.lookup_turn_prefix(prompt, identity, request.turn->metadata);
            if (partial && retention_.fixed_prefill_row_bytes)
                shared = std::min(shared, backend_.lane_prefill_rows(partial->state.ranks.front()));
            rows = CohortPrefillPrefix::aligned(shared, align);
            hit = std::move(partial);
        }
    } else if (!turn && prompt_mode()) {
        hit = cache_.lookup(prompt, identity, key);
        std::uint64_t ram_rows = hit ? hit->state.tokens.size() : 0U;
        if (!variant && disk_root_enabled_ && request.stable_prefix != 0U) {
            const auto align = std::max<std::uint64_t>(backend_.lane_restore_alignment(), 1U);
            const auto disk_root_rows = CohortPrefillPrefix::aligned(
                std::min<std::uint64_t>(request.stable_prefix, prompt.size() - 1U), align);
            if (disk_root_rows > ram_rows) {
                const auto prefix = std::span(prompt).first(static_cast<std::size_t>(disk_root_rows));
                const auto contract = root_contract_key(
                    identity, retention_.fixed_prefill_row_bytes, align, request.cache_template, key);
                const auto prefix_hash = root_prefix_hash(contract, prefix);
                if (key) {
                    if (const auto it = leaf_root_ram_.find(prefix_hash); it != leaf_root_ram_.end()) {
                        if (auto cached = it->second.lock();
                            cached && cached->identity == identity &&
                            cached->state.tokens.size() == disk_root_rows &&
                            std::ranges::equal(cached->state.tokens, prefix)) {
                            hit = std::move(cached);
                            ram_rows = disk_root_rows;
                        } else {
                            leaf_root_ram_.erase(it);
                        }
                    }
                }
                if (disk_root_rows > ram_rows) {
                    if (auto disk_hit = load_disk_root(
                            prompt, request.stable_prefix, request.cache_template, key, &disk_root_hash,
                            request.prefix_route_chains, request.prefix_route_chains_tracked)) {
                        hit = std::move(disk_hit);
                        loaded_from_disk = true;
                        if (key && !disk_root_hash.empty()) remember_leaf_root_ram(disk_root_hash, hit);
                    }
                }
            }
        }
        if (hit) rows = hit->state.tokens.size();
    } else {
        return 0;  // neither a hit nor a miss
    }
    if (!hit || rows == 0U || rows > prompt.size() - 1U) {
        ++stats_.misses;
        return 0;
    }
    restore_rows_ = rows;
    bool restored = false;
    try {
        restored = store_.restore_prompt_prefix(handle, hit->state, rows);
    } catch (const std::exception& ex) {
        if (loaded_from_disk) {
            if (!disk_root_hash.empty()) {
                {
                    std::lock_guard<std::mutex> lock(disk_root_mutex_);
                    disk_root_repair_.insert(disk_root_hash);
                }
                leaf_root_ram_.erase(disk_root_hash);
            }
            cache_.purge_prefixes(hit->state.tokens, identity);
        }
        // the lease is poisoned and the backend lane unusable: the request fails, retire releases both
        ++stats_.restore_failed;
        throw std::runtime_error(std::string("cohort lane restore failed: ") + ex.what());
    }
    if (!restored) {
        if (loaded_from_disk) {
            if (!disk_root_hash.empty()) {
                {
                    std::lock_guard<std::mutex> lock(disk_root_mutex_);
                    disk_root_repair_.insert(disk_root_hash);
                }
                leaf_root_ram_.erase(disk_root_hash);
            }
            cache_.purge_prefixes(hit->state.tokens, identity);
        }
        ++stats_.restore_declined;
        ++stats_.misses;
        return 0;
    }
    ++stats_.hits;
    if (turn) ++stats_.turn_hits;
    stats_.restored_rows += rows;
    return rows;
}

void CohortLaneStore::sync(session::KvHandle handle, std::span<const std::uint32_t> committed) {
    // The lease's token index follows the lane lazily: the restored prefix, then every committed row since.
    const auto consumed = store_.consumed(handle);
    if (committed.size() < consumed) throw std::logic_error("cohort lane store: the lane lost committed rows");
    const auto known = store_.tokens(handle);
    if (!std::equal(known.begin(), known.end(), committed.begin()))
        throw std::logic_error("cohort lane store: committed rows differ from the restored prefix");
    const auto tail = committed.subspan(static_cast<std::size_t>(consumed));
    store_.reserve_consumed(handle, tail.size());
    store_.append_consumed(handle, tail);
}

std::shared_ptr<session::PrefixSnapshot> CohortLaneStore::capture(std::uint32_t lane,
                                                                  std::span<const std::uint32_t> committed) {
    const auto handle = handle_of(lane);
    sync(handle, committed);
    capture_rows_ = committed.size();
    auto snap = std::make_shared<session::PrefixSnapshot>();
    snap->identity = prompt_identity(retention_.identity, backend_.lane_prefill_variant(lane));
    snap->state = store_.capture_prompt(handle);
    if (const auto width = retention_.fixed_prefill_row_bytes; width &&
        (capture_rows_ > UINT64_MAX / width || snap->state.bytes != capture_rows_ * width))
        throw std::runtime_error("cohort capture: fixed-size state differs from its declared size");
    snap->attention_frontier = snap->recurrent_frontier = snap->state.consumed;
    return snap;
}

void CohortLaneStore::prompt_leaf(std::uint32_t lane, const CohortRequest& request,
        std::span<const std::uint32_t> committed, std::shared_ptr<const session::PromptLeaf> leaf) noexcept {
    if (!request.retain || request.turn || !prompt_mode() || !retention_.policy.store ||
        !leaf || !std::ranges::equal(committed, request.prompt)) return;
    try {
        auto snapshot = capture(lane, committed);
        attach_route_chains(*snapshot, request);
        if (cache_.admit_leaf(snapshot, std::move(leaf))) {
            ++stats_.checkpoints;
            ++stats_.leaves_kept;
            leaf_retained_[lane] = 1;
        }
    } catch (...) {
        ++stats_.capture_failed;
    }
}

void CohortLaneStore::prompt_read(std::uint32_t lane, const CohortRequest& request,
                                  std::span<const std::uint32_t> committed) noexcept {
    if (!request.retain || request.turn || !prompt_mode() || !retention_.policy.store || committed.empty()) return;
    try {
        const auto align = std::max<std::uint64_t>(backend_.lane_restore_alignment(), 1U);
        if (const auto width = retention_.fixed_prefill_row_bytes) {
            const auto rows = CohortPrefillPrefix::aligned(committed.size(), align);
            if (!rows || rows > UINT64_MAX / width ||
                !cache_.can_admit_prompt(retention_.identity, rows, rows * width)) return;
            committed = committed.first(static_cast<std::size_t>(rows));
        } else if (align > 1U && committed.size() % align != 0U) {
            return;
        }
        auto snap = capture(lane, committed);
        attach_route_chains(*snap, request);
        const bool admitted = cache_.admit(snap);
        if (admitted) ++stats_.checkpoints;
        if (disk_root_enabled_ && snap->identity == retention_.identity && request.stable_prefix != 0U) {
            const auto expected_root = CohortPrefillPrefix::aligned(request.stable_prefix, align);
            if (expected_root != 0U && committed.size() == expected_root &&
                committed.size() < request.prompt.size()) {
                const session::PromptLeafKey* leaf_key =
                    (lane < lane_leaf_key_.size() && lane_leaf_key_[lane]) ? &*lane_leaf_key_[lane] : nullptr;
                if (admitted || leaf_key != nullptr) {
                    if (leaf_key) {
                        const auto contract = root_contract_key(
                            retention_.identity, retention_.fixed_prefill_row_bytes, align,
                            request.cache_template, leaf_key);
                        if (auto owned = exact_cached_prefix(cache_, retention_.identity, snap->state.tokens)) {
                            remember_leaf_root_ram(root_prefix_hash(contract, snap->state.tokens), owned);
                        }
                    }
                    save_disk_root(snap, request.cache_template, leaf_key);
                }
            }
        }
    } catch (...) {
        ++stats_.capture_failed;
    }
}

void CohortLaneStore::retire(std::uint32_t lane, const CohortRequest& request,
                             std::span<const std::uint32_t> committed, bool complete) noexcept {
    ResidentLane prev{};
    if (lane < resident_.size()) prev = std::exchange(resident_[lane], {});
    std::optional<ResidentEvictionRecord> pending_eviction;
    if (prev.prompt_rows != 0U) {
        pending_eviction = ResidentEvictionRecord{
            .prompt_rows = prev.prompt_rows,
            .restored_rows = 0U,
            .route_chains = std::move(prev.route_chains),
            .route_chains_tracked = prev.route_chains_tracked,
            .token_digest = prev.token_digest,
        };
    } else if (prev.active_prev) {
        pending_eviction = std::move(prev.active_prev);
    }
    bool resident_captured = false;
    std::uint64_t captured_rows = 0U;
    try {
        if (complete && request.retain && retention_.policy.store && !committed.empty()) {
            const auto limit = backend_.lane_reuse_limit(lane);
            if (limit < committed.size()) committed = committed.first(static_cast<std::size_t>(limit));
            if (resident_mode(request)) {
                const auto prompt_rows = std::min(request.prompt.size(), committed.size());
                const bool keep_reply = retention_.resident == CohortRetention::Resident::conversation &&
                                        request.retain_resident_reply;
                const auto rows = retention_.fixed_prefill_row_bytes
                    ? CohortPrefillPrefix::aligned(prompt_rows, backend_.lane_restore_alignment())
                    : (keep_reply ? committed.size() : prompt_rows);
                if (rows) {
                    const auto kept = committed.first(static_cast<std::size_t>(rows));
                    backend_.capture(lane, kept);
                    resident_[lane].prompt_rows = std::min<std::uint64_t>(prompt_rows, rows);
                    resident_[lane].route_chains = request.prefix_route_chains;
                    resident_[lane].route_chains_tracked = request.prefix_route_chains_tracked;
                    resident_[lane].token_digest = prefix_token_digest(retention_.identity, kept);
                    resident_captured = true;
                    captured_rows = rows;
                    ++stats_.terminal_kept;
                }
            } else if (request.turn && turn_mode() &&
                       (retention_.fixed_prefill_row_bytes || backend_.decode_rows_reusable())) {
                const auto& turn = *request.turn;
                const auto bound = turn_bound(retention_, turn, committed.size());
                if (auto credit = bound ? cache_.reserve_turn(retention_.identity, turn.metadata, committed.size(), bound)
                                        : PrefixStateCache::Reservation{}) {
                    auto snap = capture(lane, committed);
                    if (snap->state.bytes > bound) throw std::runtime_error("turn exceeds its bound");
                    attach_route_chains(*snap, request);
                    snap->turn = turn.metadata;
                    if (cache_.admit(std::move(snap), &credit)) ++stats_.turn_admitted;
                    else ++stats_.turn_refused;
                } else {
                    ++stats_.turn_refused;
                }
            } else if (!retention_.fixed_prefill_row_bytes && backend_.decode_rows_reusable() && !request.turn && prompt_mode() &&
                       !(leaf_retained_[lane] && committed.size() == request.prompt.size())) {
                auto snap = capture(lane, committed);
                attach_route_chains(*snap, request);
                if (cache_.admit(std::move(snap))) ++stats_.terminal_kept;
            }
        }
    } catch (...) {
        ++stats_.capture_failed;
    }
    if (pending_eviction) {
        try {
            if (!resident_captured) {
                record_resident_eviction(pending_eviction->route_chains,
                                         pending_eviction->route_chains_tracked,
                                         pending_eviction->token_digest);
            } else {
                const auto& cur = resident_[lane];
                if (pending_eviction->route_chains_tracked) {
                    const bool full_capture = captured_rows >= request.prompt.size() && cur.route_chains_tracked;
                    std::vector<std::uint64_t> evicted_chains;
                    if (full_capture) {
                        for (const std::uint64_t h : pending_eviction->route_chains) {
                            if (std::find(cur.route_chains.begin(), cur.route_chains.end(), h) == cur.route_chains.end()) {
                                evicted_chains.push_back(h);
                            }
                        }
                    } else {
                        evicted_chains = pending_eviction->route_chains;
                    }
                    if (!evicted_chains.empty() ||
                        (pending_eviction->route_chains.empty() &&
                         (pending_eviction->restored_rows < pending_eviction->prompt_rows ||
                          captured_rows < pending_eviction->prompt_rows))) {
                        record_resident_eviction(evicted_chains, true, pending_eviction->token_digest);
                    }
                } else if (cur.token_digest != pending_eviction->token_digest) {
                    record_resident_eviction({}, false, pending_eviction->token_digest);
                }
            }
        } catch (...) {
            const std::lock_guard lock(eviction_mutex_);
            ++eviction_status_.eviction_epoch;
            eviction_status_.evicted_chains.clear();
            eviction_status_.evicted_digests.clear();
            eviction_status_.full_invalidation = true;
        }
    }
    release(lane);
}

session::RankState CohortLaneStore::view(std::uint32_t lane, std::uint64_t rows) const {
    const auto handle = handle_of(lane);
    (void)handle;
    return backend_.capture_lane(lane, rows, CohortBackend::LaneStatePurpose::view);
}

std::shared_ptr<const session::PrefixSnapshot> CohortLaneStore::named(std::span<const std::uint32_t> prompt,
                                                                      const CohortTurn& turn) const {
    if (!turn_mode() || !turn.metadata.known()) return {};
    return cache_.lookup_turn(prompt, retention_.identity, turn.metadata);
}

namespace {
namespace fs = std::filesystem;
namespace image_io = session::state_image;

constexpr std::string_view kManifestName = "manifest";
constexpr std::string_view kGenerationPrefix = "gen-";
constexpr std::string_view kTurnName = "turn";
constexpr std::string_view kLaneName = "lane";
constexpr std::string_view kAttachmentPrefix = "attachment.";

// every field that decides whether a saved turn may be restored here (identity, then the turn's own metadata)
std::string turn_key(const session::Identity& id, const session::TurnMetadata& turn) {
    return id.model + "|" + id.profile + "|" + id.state_format + "|" + std::to_string(id.ranks) + "|" +
           turn.conversation + "|" + turn.template_id + "|" + turn.topology;
}
// The turn file names its generation: a turn file moved under another manifest is another layout.
std::string turn_layout(const session::Identity& id, const session::TurnMetadata& turn, const std::string& generation) {
    return "cohort-lane-store-turn/v2|" + turn_key(id, turn) + "|" + generation;
}
std::string manifest_layout(const session::Identity& id, const session::TurnMetadata& turn) {
    return "cohort-lane-store-manifest/v1|" + turn_key(id, turn);
}

struct SavedFile {
    std::string name;  // within the generation directory
    std::uint64_t bytes = 0, fnv = 0;
    bool operator==(const SavedFile&) const = default;
};

bool plain_name(std::string_view name, std::size_t limit) {
    if (name.empty() || name.size() > limit || name.front() == '.') return false;
    return std::ranges::all_of(name, [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
    });
}
bool attachment_name(std::string_view name) { return plain_name(name, 64U) && name.find('.') == std::string_view::npos; }
bool generation_name(std::string_view name) {
    return name.size() == kGenerationChars &&
           std::ranges::all_of(name, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

SavedFile digest_of(std::string name, std::span<const std::byte> bytes) {
    return {std::move(name), bytes.size(), image_io::fnv64(bytes)};
}
// A lane share can be as large as the lane state: digest it in pieces.
SavedFile digest_file(const std::string& path, std::string name) {
    std::ifstream in(fs::path(path), std::ios::binary);
    if (!in) throw std::runtime_error("cohort lane store: cannot read " + name + " of the saved turn");
    SavedFile out{std::move(name), 0U, image_io::fnv64({})};
    std::vector<char> piece(std::size_t{1} << 20U);
    while (in) {
        in.read(piece.data(), static_cast<std::streamsize>(piece.size()));
        const auto n = static_cast<std::size_t>(in.gcount());
        out.fnv = image_io::fnv64(std::as_bytes(std::span(piece.data(), n)), out.fnv);
        out.bytes += n;
    }
    if (in.bad()) throw std::runtime_error("cohort lane store: reading " + out.name + " of the saved turn failed");
    return out;
}

// Verified format/layout/checksum corruption on disk (distinct from transient I/O, lock, or allocation failures).
struct CorruptGenerationError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Manifest {
    std::string generation;
    std::uint64_t position = 0;
    std::vector<SavedFile> files;
};

std::vector<std::byte> encode_manifest(const Manifest& manifest, const std::string& layout) {
    image_io::Image image;
    image.layout = layout;
    image.position = manifest.position;
    image_io::Region generation{"generation", {}};
    image_io::detail::put_raw(generation.bytes, manifest.generation.data(), manifest.generation.size());
    image_io::Region files{"files", {}};
    for (const auto& file : manifest.files) {
        image_io::detail::put_u64(files.bytes, file.name.size());
        image_io::detail::put_raw(files.bytes, file.name.data(), file.name.size());
        image_io::detail::put_u64(files.bytes, file.bytes);
        image_io::detail::put_u64(files.bytes, file.fnv);
    }
    image.regions.push_back(std::move(generation));
    image.regions.push_back(std::move(files));
    return image_io::encode(image);
}

Manifest decode_manifest(std::span<const std::byte> raw, const std::string& layout) {
    image_io::Image image;
    try {
        image = image_io::decode(raw, layout);
    } catch (const std::runtime_error& ex) {
        throw CorruptGenerationError(ex.what());
    }
    if (!image.tokens.empty() || image.regions.size() != 2U || image.regions[0].name != "generation" ||
        image.regions[1].name != "files")
        throw CorruptGenerationError("cohort lane store: the saved turn's manifest has another shape");
    Manifest out;
    out.position = image.position;
    const auto& generation = image.regions[0].bytes;
    out.generation.assign(reinterpret_cast<const char*>(generation.data()), generation.size());
    if (!generation_name(out.generation))
        throw CorruptGenerationError("cohort lane store: the saved turn's manifest names no generation");
    image_io::detail::Reader reader(image.regions[1].bytes);
    while (reader.left() != 0U) {
        SavedFile file;
        try {
            const auto name = reader.take(reader.u64("manifest file name"), "manifest file name");
            file.name.assign(reinterpret_cast<const char*>(name.data()), name.size());
            file.bytes = reader.u64("manifest file size");
            file.fnv = reader.u64("manifest file digest");
        } catch (const std::runtime_error& ex) {
            throw CorruptGenerationError(ex.what());
        }
        // A file name is a plain name inside the generation directory, never a path.
        if (!plain_name(file.name, 128U) ||
            std::ranges::any_of(out.files, [&](const SavedFile& seen) { return seen.name == file.name; }))
            throw CorruptGenerationError("cohort lane store: the saved turn's manifest names an invalid file");
        out.files.push_back(std::move(file));
    }
    return out;
}

const SavedFile& recorded(const Manifest& manifest, std::string_view name) {
    const auto it = std::ranges::find_if(manifest.files, [&](const SavedFile& file) { return file.name == name; });
    if (it == manifest.files.end())
        throw CorruptGenerationError("cohort lane store: the saved turn's manifest does not record " + std::string(name));
    return *it;
}
void require_recorded(const Manifest& manifest, const SavedFile& found) {
    if (!(recorded(manifest, found.name) == found))
        throw CorruptGenerationError("cohort lane store: " + found.name + " is not the file of the saved turn's generation");
}

std::string new_generation(const std::string& directory) {
    static std::atomic<std::uint64_t> sequence{0};
    std::random_device entropy;
    for (;;) {
        std::uint64_t value = (std::uint64_t{entropy()} << 32U) ^ std::uint64_t{entropy()};
        value ^= static_cast<std::uint64_t>(std::chrono::system_clock::now().time_since_epoch().count()) * 0x9E3779B97F4A7C15ULL;
        value += sequence.fetch_add(1U, std::memory_order_relaxed);
        char hex[kGenerationChars + 1U];
        std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(value));
        std::string generation(hex, kGenerationChars);
        // A generation directory is written once: never reuse a name that exists, published or abandoned.
        if (!fs::exists(fs::path(directory) / (std::string(kGenerationPrefix) + generation))) return generation;
    }
}

std::string generation_directory(const std::string& directory, const std::string& generation) {
    return directory + "/" + std::string(kGenerationPrefix) + generation;
}

// The files of a lane share inside its generation directory, as names.
std::vector<std::string> lane_file_names(const CohortBackend& backend, const std::string& generation_dir) {
    const std::string prefix = generation_dir + "/";
    std::vector<std::string> names;
    for (const auto& path : backend.lane_state_local_files(prefix + std::string(kLaneName))) {
        if (path.size() <= prefix.size() || path.compare(0U, prefix.size(), prefix) != 0 ||
            !plain_name(std::string_view(path).substr(prefix.size()), 128U))
            throw std::logic_error("cohort lane store: the backend names a lane state file outside its generation");
        names.push_back(path.substr(prefix.size()));
    }
    if (names.empty()) throw std::logic_error("cohort lane store: the backend names no lane state file");
    return names;
}

std::optional<Manifest> published(const std::string& directory, const std::string& layout) noexcept {
    try {
        std::vector<std::uint8_t> raw;
        session::checkpoint_io::read(directory + "/" + std::string(kManifestName), raw,
                                     session::checkpoint_io::DirectIo::buffered, false);
        return decode_manifest(std::as_bytes(std::span(raw)), layout);
    } catch (...) {
        return std::nullopt;
    }
}

void remove_other_generations(const std::string& directory, const std::string& keep) noexcept {
    std::error_code ec;
    for (fs::directory_iterator it(fs::path(directory), ec), end; !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        if (name.size() != kGenerationPrefix.size() + kGenerationChars || name.compare(0U, kGenerationPrefix.size(), kGenerationPrefix) != 0 ||
            !generation_name(std::string_view(name).substr(kGenerationPrefix.size())) ||
            name.compare(kGenerationPrefix.size(), std::string::npos, keep) == 0)
            continue;
        std::error_code removed;
        if (it->is_directory(removed)) fs::remove_all(it->path(), removed);
    }
}

std::string root_manifest_layout(const std::string& contract_key, const std::string& prefix_hash) {
    return "cohort-lane-store-root-manifest/v1|" + contract_key + "|" + prefix_hash;
}

std::string root_item_layout(const std::string& contract_key, const std::string& prefix_hash,
                             const std::string& generation) {
    return "cohort-lane-store-root/v1|" + contract_key + "|" + prefix_hash + "|" + generation;
}

std::string root_entry_directory(const std::string& base_dir, const std::string& prefix_hash) {
    return base_dir + "/" + std::string(kRootDirPrefix) + prefix_hash;
}

// Persistent per-root lock basename placed in disk_root_dir_ (outside entry_dir) so cleanup of a verified-corrupt
// entry_dir never unlinks an active lock inode or fails on Windows due to an open handle inside entry_dir.
std::string root_lock_name(std::string_view prefix_hash) {
    return ".root-" + std::string(prefix_hash) + ".lock";
}

std::uint64_t directory_bytes(const fs::path& dir) noexcept {
    std::uint64_t total = 0;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end;
         !ec && it != end; it.increment(ec)) {
        std::error_code file_ec;
        if (it->is_regular_file(file_ec) && !file_ec) {
            const auto sz = it->file_size(file_ec);
            if (!file_ec) total += sz;
        }
    }
    return total;
}

fs::file_time_type root_entry_mtime(const fs::path& entry_dir) noexcept {
    std::error_code ec;
    const auto mt = fs::last_write_time(entry_dir / std::string(kManifestName), ec);
    if (!ec) return mt;
    ec.clear();
    const auto dir_mt = fs::last_write_time(entry_dir, ec);
    if (!ec) return dir_mt;
    return fs::file_time_type::min();
}

template <typename ItemLayoutFn>
void save_generation_files(CohortBackend& backend, const session::PrefixSnapshot& snap,
                           const std::string& directory, const std::string& layout,
                           ItemLayoutFn&& item_layout,
                           std::span<const CohortTurnAttachment> attachments,
                           session::checkpoint_io::LockMode lock_mode = session::checkpoint_io::LockMode::blocking) {
    namespace io = session::checkpoint_io;
    io::create_directories(directory, true);
    const io::DirectoryLock writer(directory, lock_mode);  // one saver per directory
    Manifest manifest;
    manifest.generation = new_generation(directory);
    manifest.position = snap.state.consumed;
    const auto generation_dir = generation_directory(directory, manifest.generation);
    // Everything below writes inside the new generation directory. The published manifest and the generation it
    // names are untouched until the manifest replacement, so a failure here costs only this directory.
    struct Abandon {
        CohortBackend& backend;
        const std::string& root_dir;
        const std::string& generation;
        const std::string& dir;
        bool armed = true;
        bool peer_saved = false;
        ~Abandon() {
            if (!armed) return;
            std::error_code ec;
            fs::remove_all(fs::path(dir), ec);
            if (peer_saved) {
                try {
                    backend.discard_lane_state_generation(root_dir, generation);
                } catch (...) {
                    // Best-effort peer cleanup while abandoning a failed save.
                }
            }
        }
    } abandon{backend, directory, manifest.generation, generation_dir};
    io::create_directories(generation_dir, true);
    const auto lane_base = generation_dir + "/" + std::string(kLaneName);
    const auto lane_digests = backend.save_lane_state_digested(snap.state.ranks.front(), lane_base);
    abandon.peer_saved = true;
    for (auto& name : lane_file_names(backend, generation_dir)) {
        const auto path = generation_dir + "/" + name;
        bool matched = false;
        if (lane_digests) {
            for (const auto& d : *lane_digests) {
                if (d.path == path) {
                    manifest.files.push_back(SavedFile{std::move(name), d.bytes, d.fnv});
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) manifest.files.push_back(digest_file(path, std::move(name)));
    }
    image_io::Image image;
    image.layout = item_layout(manifest.generation);
    image.position = snap.state.consumed;
    image.tokens = snap.state.tokens;
    std::uint64_t turn_fnv = 0;
    const auto encoded = image_io::encode(image, &turn_fnv);
    io::atomic_write(generation_dir + "/" + std::string(kTurnName), encoded);
    manifest.files.push_back(SavedFile{std::string(kTurnName), encoded.size(), turn_fnv});
    for (const auto& attachment : attachments) {
        auto name = std::string(kAttachmentPrefix) + attachment.name;
        io::atomic_write(generation_dir + "/" + name, attachment.bytes);
        manifest.files.push_back(digest_of(std::move(name), attachment.bytes));
    }
    io::sync_directory(generation_dir, true);
    try {
        // The one publication: before it a load sees the previous generation, after it this one.
        io::atomic_write(directory + "/" + std::string(kManifestName), encode_manifest(manifest, layout));
    } catch (...) {
        // A failure after the replacement (the parent's sync) leaves this generation published: keep its files.
        if (const auto now = published(directory, layout); now && now->generation == manifest.generation) abandon.armed = false;
        throw;
    }
    abandon.armed = false;
    remove_other_generations(directory, manifest.generation);
    try {
        backend.prune_lane_state_generations(directory, manifest.generation);
    } catch (...) {
        // Best-effort peer cleanup: the new generation is already published.
    }
}

struct VerifiedGeneration {
    Manifest manifest;
    std::string generation_dir;
    image_io::Image image;
};

template <typename ItemLayoutFn>
VerifiedGeneration read_generation_metadata(const std::string& directory, const std::string& layout,
                                            ItemLayoutFn&& item_layout, std::vector<std::uint8_t>& raw,
                                            std::optional<std::string>* seen_generation = nullptr,
                                            std::optional<SavedFile>* seen_manifest_raw = nullptr) {
    namespace io = session::checkpoint_io;
    const auto manifest_path = directory + "/" + std::string(kManifestName);
    io::read(manifest_path, raw, io::DirectIo::buffered, false);
    if (seen_manifest_raw) *seen_manifest_raw = digest_of(std::string(kManifestName), std::as_bytes(std::span(raw)));
    auto manifest = decode_manifest(std::as_bytes(std::span(raw)), layout);
    if (seen_generation) *seen_generation = manifest.generation;
    auto generation_dir = generation_directory(directory, manifest.generation);
    const auto& turn_rec = recorded(manifest, kTurnName);
    io::read(generation_dir + "/" + std::string(kTurnName), raw, io::DirectIo::buffered, false);
    if (raw.size() != turn_rec.bytes)
        throw CorruptGenerationError("cohort lane store: turn file size disagrees with manifest");
    image_io::Image image;
    std::uint64_t turn_fnv = 0;
    try {
        image = image_io::decode(std::as_bytes(std::span(raw)), item_layout(manifest.generation), &turn_fnv);
    } catch (const std::runtime_error& ex) {
        throw CorruptGenerationError(ex.what());
    }
    require_recorded(manifest, SavedFile{std::string(kTurnName), raw.size(), turn_fnv});
    if (image.position != image.tokens.size() || image.tokens.empty() || !image.regions.empty() ||
        image.position != manifest.position)
        throw CorruptGenerationError("cohort lane store: saved turn frontier and tokens disagree");
    return {std::move(manifest), std::move(generation_dir), std::move(image)};
}

bool published_root_matches(const CohortBackend& backend, const session::PrefixSnapshot& snap,
                            const std::string& entry_dir, const std::string& layout,
                            const std::string& contract, const std::string& prefix_hash) noexcept {
    try {
        std::error_code ec;
        if (!fs::exists(fs::path(entry_dir) / std::string(kManifestName), ec) || ec) return false;
        std::vector<std::uint8_t> raw;
        auto gen = read_generation_metadata(
            entry_dir, layout,
            [&](const std::string& g) { return root_item_layout(contract, prefix_hash, g); },
            raw);
        if (gen.manifest.position != snap.state.consumed || gen.image.tokens != snap.state.tokens) return false;
        for (const auto& file : gen.manifest.files) {
            if (file.name.compare(0U, kAttachmentPrefix.size(), kAttachmentPrefix) == 0) return false;
            if (file.name == kTurnName) continue;
            const auto path = fs::path(gen.generation_dir) / file.name;
            if (!fs::is_regular_file(path, ec) || ec) return false;
            const auto sz = fs::file_size(path, ec);
            if (ec || sz != file.bytes) return false;
        }
        for (const auto& name : lane_file_names(backend, gen.generation_dir)) (void)recorded(gen.manifest, name);
        return true;
    } catch (...) {
        return false;
    }
}

session::RankState verify_and_load_generation_lane(CohortBackend& backend, const VerifiedGeneration& gen,
                                                   bool allow_attachments,
                                                   std::vector<CohortTurnAttachment>* loaded_attachments,
                                                   std::vector<std::uint8_t>& raw) {
    namespace io = session::checkpoint_io;
    const auto lane_names = lane_file_names(backend, gen.generation_dir);
    std::vector<CohortBackend::LaneStateFileDigest> expected_lane_files;
    expected_lane_files.reserve(lane_names.size());
    for (const auto& name : lane_names) {
        const auto& rec = recorded(gen.manifest, name);
        expected_lane_files.push_back({gen.generation_dir + "/" + name, rec.bytes, rec.fnv});
    }
    // Every file this rank reads belongs to the manifest's generation, byte for byte, before the backend sees one.
    for (const auto& file : gen.manifest.files) {
        const auto path = gen.generation_dir + "/" + file.name;
        if (file.name.compare(0U, kAttachmentPrefix.size(), kAttachmentPrefix) == 0) {
            if (!allow_attachments)
                throw CorruptGenerationError("cohort lane store: unexpected attachment in saved root checkpoint");
            io::read(path, raw, io::DirectIo::buffered, false);
            const auto bytes = std::as_bytes(std::span(raw));
            require_recorded(gen.manifest, digest_of(file.name, bytes));
            if (loaded_attachments)
                loaded_attachments->push_back(
                    {file.name.substr(kAttachmentPrefix.size()), std::vector<std::byte>(bytes.begin(), bytes.end())});
        } else if (file.name != kTurnName &&
                   std::ranges::find(lane_names, file.name) == lane_names.end()) {
            require_recorded(gen.manifest, digest_file(path, file.name));
        }
    }
    const auto lane_path = gen.generation_dir + "/" + std::string(kLaneName);
    try {
        session::RankState verified;
        if (backend.load_lane_state_verified(lane_path, expected_lane_files, verified)) {
            return verified;
        }
    } catch (const lane_state_file::CorruptError& ex) {
        throw CorruptGenerationError(ex.what());
    }
    for (const auto& name : lane_names) {
        require_recorded(gen.manifest, digest_file(gen.generation_dir + "/" + name, name));
    }
    return backend.load_lane_state(lane_path);
}
} // namespace

void CohortLaneStore::remember_leaf_root_ram(
    const std::string& prefix_hash, const std::shared_ptr<const session::PrefixSnapshot>& snap) noexcept {
    if (prefix_hash.empty() || !snap) return;
    for (auto it = leaf_root_ram_.begin(); it != leaf_root_ram_.end();) {
        if (it->second.expired()) it = leaf_root_ram_.erase(it);
        else ++it;
    }
    leaf_root_ram_[prefix_hash] = snap;
}

void CohortLaneStore::flush_disk_roots() noexcept {
    std::unique_lock<std::mutex> lock(disk_root_mutex_);
    disk_writer_idle_cv_.wait(lock, [this] {
        return disk_writer_queue_.empty() && !disk_writer_active_;
    });
}

void CohortLaneStore::stop_disk_writer() noexcept {
    std::deque<DiskRootSaveJob> dropped;
    {
        std::lock_guard<std::mutex> lock(disk_root_mutex_);
        disk_writer_stop_ = true;
        dropped.swap(disk_writer_queue_);
        disk_writer_pending_bytes_ = 0U;
        if (!disk_writer_active_) disk_writer_idle_cv_.notify_all();
    }
    dropped.clear();  // release pinned snapshots outside the mutex
    disk_writer_cv_.notify_all();
    if (disk_writer_thread_.joinable()) disk_writer_thread_.join();
}

void CohortLaneStore::disk_writer_loop() noexcept {
    for (;;) {
        DiskRootSaveJob job;
        {
            std::unique_lock<std::mutex> lock(disk_root_mutex_);
            disk_writer_cv_.wait(lock, [this] { return disk_writer_stop_ || !disk_writer_queue_.empty(); });
            if (disk_writer_stop_) break;
            if (disk_writer_queue_.empty()) continue;
            job = std::move(disk_writer_queue_.front());
            disk_writer_queue_.pop_front();
            disk_writer_pending_bytes_ =
                disk_writer_pending_bytes_ > job.bytes ? disk_writer_pending_bytes_ - job.bytes : 0U;
            disk_writer_active_ = true;
            disk_writer_active_hash_ = job.prefix_hash;
        }
        execute_disk_root_save(job);
        {
            std::lock_guard<std::mutex> lock(disk_root_mutex_);
            disk_writer_active_ = false;
            disk_writer_active_hash_.clear();
            if (disk_writer_queue_.empty() || disk_writer_stop_) disk_writer_idle_cv_.notify_all();
        }
    }
}

void CohortLaneStore::gc_disk_roots(std::string_view keep_prefix_hash) noexcept {
    if (!disk_root_enabled_ || disk_root_max_bytes_ == 0U || disk_root_dir_.empty()) return;
    try {
        namespace io = session::checkpoint_io;
        struct Candidate {
            fs::path path;
            std::string hash;
            std::uint64_t bytes = 0;
            fs::file_time_type mtime = fs::file_time_type::min();
        };
        std::vector<Candidate> candidates;
        std::uint64_t total_bytes = 0;
        std::error_code ec;
        for (fs::directory_iterator it(fs::path(disk_root_dir_), ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code dir_ec;
            if (!it->is_directory(dir_ec) || dir_ec) continue;
            const auto name = it->path().filename().string();
            if (name.size() != kRootDirPrefix.size() + kGenerationChars ||
                name.compare(0U, kRootDirPrefix.size(), kRootDirPrefix) != 0)
                continue;
            const auto hash = name.substr(kRootDirPrefix.size());
            if (!generation_name(hash)) continue;
            const auto sz = directory_bytes(it->path());
            total_bytes += sz;
            candidates.push_back({it->path(), hash, sz, root_entry_mtime(it->path())});
        }
        if (total_bytes <= disk_root_max_bytes_) return;
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            if (a.mtime != b.mtime) return a.mtime < b.mtime;
            return a.hash < b.hash;
        });
        for (const auto& c : candidates) {
            if (total_bytes <= disk_root_max_bytes_) break;
            if (c.hash == keep_prefix_hash) continue;
            try {
                const io::DirectoryLock victim_lock(disk_root_dir_, io::LockMode::nonblocking,
                                                    root_lock_name(c.hash));
                std::error_code exist_ec;
                if (!fs::exists(c.path, exist_ec) || exist_ec) {
                    total_bytes = total_bytes > c.bytes ? total_bytes - c.bytes : 0U;
                    continue;
                }
                std::error_code rm_ec;
                fs::remove_all(c.path, rm_ec);
                std::error_code after_ec;
                if (!rm_ec || !fs::exists(c.path, after_ec)) {
                    try {
                        backend_.discard_lane_state_generation(c.path.string(), {});
                    } catch (...) {
                        // Best-effort peer cleanup after evicting an old root directory.
                    }
                    total_bytes = total_bytes > c.bytes ? total_bytes - c.bytes : 0U;
                    disk_roots_evicted_.fetch_add(1U, std::memory_order_relaxed);
                }
            } catch (...) {
                // Busy lock or transient filesystem error: skip this entry without blocking.
            }
        }
    } catch (...) {
        // Best-effort GC: never fail serving or crash the background writer.
    }
}

void CohortLaneStore::execute_disk_root_save(const DiskRootSaveJob& job) noexcept {
    if (!job.snap || job.snap->state.ranks.size() != 1U || job.snap->state.tokens.empty()) return;
    bool saved = false;
    try {
        namespace io = session::checkpoint_io;
        {
            const io::DirectoryLock root_lock(disk_root_dir_, io::LockMode::nonblocking,
                                              root_lock_name(job.prefix_hash));
            bool needs_repair = false;
            {
                std::lock_guard<std::mutex> lock(disk_root_mutex_);
                needs_repair = disk_root_repair_.count(job.prefix_hash) != 0U;
            }
            if (!needs_repair &&
                published_root_matches(backend_, *job.snap, job.entry_dir, job.layout, job.contract, job.prefix_hash)) {
                return;
            }
            save_generation_files(
                backend_, *job.snap, job.entry_dir, job.layout,
                [&](const std::string& gen) { return root_item_layout(job.contract, job.prefix_hash, gen); },
                {}, io::LockMode::nonblocking);
            {
                std::lock_guard<std::mutex> lock(disk_root_mutex_);
                disk_root_repair_.erase(job.prefix_hash);
            }
            disk_roots_saved_.fetch_add(1U, std::memory_order_relaxed);
            saved = true;
        }
    } catch (...) {
        // Best-effort disk persistence: RAM checkpoint is already admitted.
    }
    if (saved) gc_disk_roots(job.prefix_hash);
}

void CohortLaneStore::save_disk_root(std::shared_ptr<const session::PrefixSnapshot> snap,
                                     std::string_view cache_template,
                                     const session::PromptLeafKey* leaf_key) noexcept {
    if (!disk_root_enabled_ || !snap || snap->state.ranks.size() != 1U || snap->state.tokens.empty()) return;
    try {
        const auto align = std::max<std::uint64_t>(backend_.lane_restore_alignment(), 1U);
        auto contract = root_contract_key(retention_.identity, retention_.fixed_prefill_row_bytes,
                                          align, cache_template, leaf_key);
        auto prefix_hash = root_prefix_hash(contract, snap->state.tokens);
        auto entry_dir = root_entry_directory(disk_root_dir_, prefix_hash);
        auto layout = root_manifest_layout(contract, prefix_hash);
        const std::uint64_t job_bytes = snapshot_pending_bytes(*snap);
        DiskRootSaveJob job{std::move(snap), std::move(contract), std::move(prefix_hash),
                            std::move(entry_dir), std::move(layout), job_bytes};
        if (!disk_root_async_) {
            execute_disk_root_save(job);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(disk_root_mutex_);
            if (disk_writer_stop_) return;
            for (auto& pending : disk_writer_queue_) {
                if (pending.prefix_hash == job.prefix_hash) {
                    const std::uint64_t base_bytes = disk_writer_pending_bytes_ > pending.bytes
                        ? disk_writer_pending_bytes_ - pending.bytes
                        : 0U;
                    if (job_bytes > disk_root_max_pending_bytes_ ||
                        base_bytes > disk_root_max_pending_bytes_ - job_bytes) {
                        return;
                    }
                    pending = std::move(job);
                    disk_writer_pending_bytes_ = base_bytes + job_bytes;
                    return;
                }
            }
            if (disk_writer_active_ && disk_writer_active_hash_ == job.prefix_hash &&
                disk_root_repair_.count(job.prefix_hash) == 0U) {
                return;
            }
            if (disk_writer_queue_.size() >= kMaxPendingDiskSaves) return;
            if (job_bytes > disk_root_max_pending_bytes_ ||
                disk_writer_pending_bytes_ > disk_root_max_pending_bytes_ - job_bytes) {
                return;
            }
            if (!disk_writer_thread_.joinable()) {
                disk_writer_thread_ = std::thread(&CohortLaneStore::disk_writer_loop, this);
            }
            disk_writer_queue_.push_back(std::move(job));
            disk_writer_pending_bytes_ += job_bytes;
        }
        disk_writer_cv_.notify_one();
    } catch (...) {
        // Best-effort disk persistence: RAM checkpoint is already admitted.
    }
}

std::shared_ptr<const session::PrefixSnapshot> CohortLaneStore::load_disk_root(
    std::span<const std::uint32_t> prompt, std::uint32_t stable_prefix,
    std::string_view cache_template, const session::PromptLeafKey* leaf_key,
    std::string* out_prefix_hash,
    std::span<const std::uint64_t> route_chains,
    bool route_chains_tracked) noexcept {
    if (!disk_root_enabled_ || stable_prefix == 0U || prompt.size() < 2U) return {};
    const auto align = std::max<std::uint64_t>(backend_.lane_restore_alignment(), 1U);
    const auto root = CohortPrefillPrefix::aligned(
        std::min<std::uint64_t>(stable_prefix, prompt.size() - 1U), align);
    if (root == 0U) return {};
    const auto prefix = prompt.first(static_cast<std::size_t>(root));
    const auto contract = root_contract_key(retention_.identity, retention_.fixed_prefill_row_bytes,
                                            align, cache_template, leaf_key);
    const auto prefix_hash = root_prefix_hash(contract, prefix);
    if (out_prefix_hash) *out_prefix_hash = prefix_hash;
    const auto entry_dir = root_entry_directory(disk_root_dir_, prefix_hash);
    std::error_code exists_ec;
    if (!fs::exists(fs::path(entry_dir), exists_ec) || exists_ec) return {};
    const auto layout = root_manifest_layout(contract, prefix_hash);
    try {
        namespace io = session::checkpoint_io;
        // Non-blocking shared read-only lock: load_disk_root runs on the admit() path, so writer contention
        // degrades to a clean cache miss while concurrent readers and read-only mounts succeed without writing.
        std::optional<io::DirectoryLock> root_lock;
        root_lock.emplace(disk_root_dir_, io::LockMode::nonblocking, root_lock_name(prefix_hash),
                          io::LockRange::platform_default, io::LockAccess::shared);
        if (!fs::exists(fs::path(entry_dir), exists_ec) || exists_ec) return {};
        std::optional<std::string> seen_generation;
        std::optional<SavedFile> seen_manifest_raw;
        try {
            std::vector<std::uint8_t> raw;
            auto gen = read_generation_metadata(
                entry_dir, layout,
                [&](const std::string& g) { return root_item_layout(contract, prefix_hash, g); },
                raw, &seen_generation, &seen_manifest_raw);
            if (gen.image.tokens.size() != root || !std::ranges::equal(gen.image.tokens, prefix))
                throw CorruptGenerationError("cohort lane store: saved root tokens do not match requested prefix");
            if (const auto width = retention_.fixed_prefill_row_bytes) {
                if (root > UINT64_MAX / width)
                    throw CorruptGenerationError("cohort lane store: saved root size overflow");
                if (!cache_.can_admit_prompt(retention_.identity, root, root * width)) return {};
            }
            std::vector<session::RankState> ranks;
            ranks.push_back(verify_and_load_generation_lane(backend_, gen, false, nullptr, raw));
            if (const auto width = retention_.fixed_prefill_row_bytes;
                width && ranks.front().bytes != root * width)
                throw CorruptGenerationError("cohort lane store: saved root has the wrong fixed-size byte count");
            auto snap = std::make_shared<session::PrefixSnapshot>();
            snap->identity = retention_.identity;
            snap->state = store_.adopt_prompt(std::move(gen.image.tokens), std::move(ranks));
            snap->attention_frontier = snap->recurrent_frontier = snap->state.consumed;
            snap->route_chains.assign(route_chains.begin(), route_chains.end());
            snap->route_chains_tracked = route_chains_tracked;
            const bool admitted = cache_.admit(snap);
            std::shared_ptr<const session::PrefixSnapshot> result = snap;
            if (admitted) {
                if (leaf_key) {
                    if (auto owned = exact_cached_prefix(cache_, retention_.identity, snap->state.tokens)) {
                        result = std::move(owned);
                    }
                }
            } else {
                if (!leaf_key || !cache_.can_admit_prompt(retention_.identity, root, snap->state.bytes)) return {};
                if (auto owned = exact_cached_prefix(cache_, retention_.identity, snap->state.tokens)) {
                    result = std::move(owned);
                }
            }
            {
                std::lock_guard<std::mutex> lock(disk_root_mutex_);
                disk_root_repair_.erase(prefix_hash);
            }
            ++stats_.disk_roots_loaded;
            return result;
        } catch (const CorruptGenerationError&) {
            // Fail-closed: upgrade to a nonblocking exclusive lock and re-verify that the published generation is
            // unchanged before removing a corrupt disk root directory. On read-only mounts, contention, or concurrent
            // republication, leave the directory intact.
            ++stats_.disk_roots_rejected;
            {
                std::lock_guard<std::mutex> lock(disk_root_mutex_);
                disk_root_repair_.insert(prefix_hash);
            }
            root_lock.reset();
            try {
                const io::DirectoryLock excl_lock(disk_root_dir_, io::LockMode::nonblocking,
                                                  root_lock_name(prefix_hash));
                bool unchanged = false;
                if (seen_generation) {
                    const auto now = published(entry_dir, layout);
                    unchanged = now && now->generation == *seen_generation;
                } else if (seen_manifest_raw) {
                    std::vector<std::uint8_t> cur;
                    io::read(entry_dir + "/" + std::string(kManifestName), cur, io::DirectIo::buffered, false);
                    unchanged = digest_of(std::string(kManifestName), std::as_bytes(std::span(cur))) == *seen_manifest_raw &&
                                !published(entry_dir, layout);
                }
                if (unchanged) {
                    std::error_code ec;
                    fs::remove_all(fs::path(entry_dir), ec);
                    try {
                        backend_.discard_lane_state_generation(entry_dir, {});
                    } catch (...) {
                        // Best-effort peer cleanup: rank 0 already removed the corrupt root directory.
                    }
                }
            } catch (...) {}
            return {};
        } catch (...) {
            // Transient I/O, allocation, or peer/backend load failure (e.g., missing/corrupt .r1): leave the on-disk
            // entry intact, but mark it for repair so a subsequent save rewrites instead of skipping.
            {
                std::lock_guard<std::mutex> lock(disk_root_mutex_);
                disk_root_repair_.insert(prefix_hash);
            }
            return {};
        }
    } catch (...) {
        // Lock contention or unavailable lock file: leave the on-disk entry intact.
        return {};
    }
}

bool CohortLaneStore::save_turn(const CohortTurn& turn, const std::string& directory,
                                std::span<const CohortTurnAttachment> attachments) {
    if (!turn_mode() || !turn.metadata.known() || !backend_.lane_state_files()) return false;
    const auto snap = cache_.latest_turn(retention_.identity, turn.metadata);
    if (!snap || snap->state.ranks.size() != 1U) return false;
    for (std::size_t i = 0; i < attachments.size(); ++i)
        if (!attachment_name(attachments[i].name) ||
            std::ranges::any_of(attachments.first(i), [&](const auto& a) { return a.name == attachments[i].name; }))
            throw std::invalid_argument("cohort lane store: invalid or repeated attachment name");
    const auto layout = manifest_layout(retention_.identity, turn.metadata);
    save_generation_files(
        backend_, *snap, directory, layout,
        [&](const std::string& gen) { return turn_layout(retention_.identity, turn.metadata, gen); },
        attachments);
    return true;
}

bool CohortLaneStore::load_turn(const CohortTurn& turn, const std::string& directory,
                                std::vector<CohortTurnAttachment>* attachments) {
    if (!turn_mode() || !turn.metadata.known() || !backend_.lane_state_files()) return false;
    const auto manifest_path = directory + "/" + std::string(kManifestName);
    if (!fs::exists(fs::path(manifest_path)) && fs::exists(fs::path(directory) / std::string(kTurnName)))
        throw std::runtime_error("cohort lane store: this session was saved without a generation manifest, so its turn and "
                                 "lane files cannot be matched; save it again");
    const auto layout = manifest_layout(retention_.identity, turn.metadata);
    for (unsigned attempt = 0; attempt < 2U; ++attempt) {
        std::optional<std::string> seen_generation;
        try {
            std::vector<std::uint8_t> raw;
            auto gen = read_generation_metadata(
                directory, layout,
                [&](const std::string& g) { return turn_layout(retention_.identity, turn.metadata, g); },
                raw, &seen_generation);
            const auto bound = turn_bound(retention_, turn, gen.image.tokens.size());
            if (!bound) {
                ++stats_.turn_refused;
                return false;
            }
            auto credit = cache_.reserve_turn(retention_.identity, turn.metadata, gen.image.tokens.size(), bound);
            if (!credit) {
                ++stats_.turn_refused;
                return false;
            }
            std::vector<CohortTurnAttachment> loaded;
            std::vector<session::RankState> ranks;
            ranks.push_back(verify_and_load_generation_lane(backend_, gen, true, &loaded, raw));
            if (ranks.front().bytes > bound || (retention_.fixed_prefill_row_bytes && ranks.front().bytes != bound))
                throw std::runtime_error("cohort lane store: saved turn exceeds its bound or has the wrong row count");
            auto snap = std::make_shared<session::PrefixSnapshot>();
            snap->identity = retention_.identity;
            snap->state = store_.adopt_prompt(std::move(gen.image.tokens), std::move(ranks));
            snap->attention_frontier = snap->recurrent_frontier = snap->state.consumed;
            snap->turn = turn.metadata;
            if (!cache_.admit(std::move(snap), &credit)) {
                ++stats_.turn_refused;
                return false;
            }
            if (attachments) *attachments = std::move(loaded);
            ++stats_.turn_admitted;
            return true;
        } catch (const std::runtime_error&) {
            if (attempt == 0U && seen_generation) {
                const auto now = published(directory, layout);
                if (now && now->generation != *seen_generation) continue;
            }
            throw;
        }
    }
    return false;
}

bool CohortLaneStore::unpin(const std::string& keep) { return cache_.unpin(keep); }

std::size_t CohortLaneStore::purge_prefixes(std::span<const std::uint32_t> prompt) noexcept {
    return cache_.purge_prefixes(prompt, retention_.identity);
}

std::size_t CohortLaneStore::invalidate_prefix_cache() noexcept {
    std::size_t removed = cache_.clear(/*notify=*/false);
    for (auto& slot : resident_) {
        if (slot.prompt_rows != 0U || slot.active_prev.has_value()) {
            slot = {};
            ++removed;
        }
    }
    if (removed != 0U) {
        const std::lock_guard lock(eviction_mutex_);
        ++eviction_status_.eviction_epoch;
        eviction_status_.evicted_chains.clear();
        eviction_status_.evicted_digests.clear();
        eviction_status_.full_invalidation = true;
    }
    return removed;
}

void CohortLaneStore::on_cache_evictions(
    std::span<const std::shared_ptr<const PrefixCacheCheckpoint>> victims, bool explicit_remove) noexcept {
    (void)explicit_remove;
    try {
        std::vector<std::uint64_t> chains;
        std::vector<std::string> digests;
        bool overflowed = false;
        std::size_t snapshots = 0U;
        const auto add_chain = [&](std::uint64_t h) {
            if (h == 0U) return;
            if (std::find(chains.begin(), chains.end(), h) != chains.end()) return;
            if (chains.size() >= kMaxEvictedChains) {
                overflowed = true;
                return;
            }
            chains.push_back(h);
        };
        const auto add_digest = [&](std::uint64_t h) {
            auto hex = hex64(h);
            if (std::find(digests.begin(), digests.end(), hex) != digests.end()) return;
            if (digests.size() >= kMaxEvictedDigests) {
                overflowed = true;
                return;
            }
            digests.push_back(std::move(hex));
        };
        for (const auto& cp : victims) {
            if (!cp || !cp->snapshot) continue;
            ++snapshots;
            const auto& snap = *cp->snapshot;
            const std::uint64_t digest = prefix_token_digest(snap.identity, snap.state.tokens);
            add_digest(digest);
            if (snap.route_chains_tracked) {
                for (const std::uint64_t h : snap.route_chains) add_chain(h);
            } else {
                add_chain(digest);
            }
        }
        if (snapshots == 0U) return;
        const std::lock_guard lock(eviction_mutex_);
        ++eviction_status_.eviction_epoch;
        eviction_status_.evicted_chains = std::move(chains);
        eviction_status_.evicted_digests = std::move(digests);
        eviction_status_.full_invalidation = overflowed;
    } catch (...) {
        // Under host OOM fall back to full invalidation so routers never keep stale affinity.
        const std::lock_guard lock(eviction_mutex_);
        ++eviction_status_.eviction_epoch;
        eviction_status_.evicted_chains.clear();
        eviction_status_.evicted_digests.clear();
        eviction_status_.full_invalidation = true;
    }
}

void CohortLaneStore::record_resident_eviction(
    std::span<const std::uint64_t> route_chains, bool route_chains_tracked, std::uint64_t token_digest) noexcept {
    try {
        std::vector<std::uint64_t> chains;
        std::vector<std::string> digests;
        bool overflowed = false;
        const std::uint64_t digest = token_digest != 0U ? token_digest : 1U;
        digests.push_back(hex64(digest));
        if (route_chains_tracked) {
            for (const std::uint64_t h : route_chains) {
                if (h == 0U) continue;
                if (std::find(chains.begin(), chains.end(), h) != chains.end()) continue;
                if (chains.size() >= kMaxEvictedChains) {
                    overflowed = true;
                    break;
                }
                chains.push_back(h);
            }
        } else {
            chains.push_back(digest);
        }
        const std::lock_guard lock(eviction_mutex_);
        ++eviction_status_.eviction_epoch;
        eviction_status_.evicted_chains = std::move(chains);
        eviction_status_.evicted_digests = std::move(digests);
        eviction_status_.full_invalidation = overflowed;
    } catch (...) {
        const std::lock_guard lock(eviction_mutex_);
        ++eviction_status_.eviction_epoch;
        eviction_status_.evicted_chains.clear();
        eviction_status_.evicted_digests.clear();
        eviction_status_.full_invalidation = true;
    }
}

PrefixCacheEvictionStatus CohortLaneStore::prefix_cache_eviction_status() const {
    const std::lock_guard lock(eviction_mutex_);
    return eviction_status_;
}

std::function<std::optional<PrefixCacheEvictionStatus>()> CohortLaneStore::make_prefix_cache_provider() const {
    return [this]() -> std::optional<PrefixCacheEvictionStatus> {
        return prefix_cache_eviction_status();
    };
}

CohortLaneStoreStats CohortLaneStore::stats() const noexcept {
    auto s = stats_;
    s.disk_roots_saved = disk_roots_saved_.load(std::memory_order_relaxed);
    s.disk_roots_evicted = disk_roots_evicted_.load(std::memory_order_relaxed);
    s.entries = cache_.size();
    s.bytes = cache_.bytes();
    return s;
}

} // namespace strix::serve
