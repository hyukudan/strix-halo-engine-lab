// Shared KV home of a cohort (strix/serve/cohort_lane_store.hpp).
#include "strix/serve/cohort_lane_store.hpp"
#include "strix/session/checkpoint_io.hpp"
#include "strix/session/state_image.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace strix::serve {
namespace {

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
      lane_handle_(backend.lanes()), slot_lane_(backend.lanes(), UINT32_MAX),
      resident_(backend.lanes()), leaf_retained_(backend.lanes()),
      store_(backend.lanes(), 1U, hooks()), cache_(home_policy(retention_.policy), retention_.owner) {}

CohortLaneStore::~CohortLaneStore() {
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

void CohortLaneStore::forget_resident(std::uint32_t lane) noexcept {
    if (lane < resident_.size()) resident_[lane] = {};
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
    const auto handle = store_.acquire();
    slot_lane_[handle.slot] = lane;
    lane_handle_[lane] = handle;
    const auto& prompt = request.prompt;
    leaf_retained_[lane] = 0;
    const auto candidate = resident_prefix_rows(lane, request);
    const auto retained_prompt = std::exchange(resident_[lane], {}).prompt_rows;
    if (!request.reuse || request.prompt_scores || prompt.empty()) return 0;
    if (key && !request.turn && prompt_mode()) {
        auto hit = cache_.lookup_leaf(prompt, retention_.identity, *key);
        if (hit && cache_.leaf_current(hit, prompt, retention_.identity, *key)) {
            restore_rows_ = prompt.size();
            try {
                // restore_prompt checks store provenance and installs every
                // rank or none. Alias the ledger lease until first selection.
                if (store_.restore_prompt(handle, hit->state)) {
                    *leaf = std::shared_ptr<const session::PromptLeaf>(hit, hit->leaf.get());
                    leaf_retained_[lane] = 1;
                    ++stats_.leaf_hits;
                    ++stats_.hits;
                    stats_.restored_rows += restore_rows_;
                    return restore_rows_;
                }
                ++stats_.restore_declined;
            } catch (...) {
                ++stats_.restore_failed;
                throw;
            }
        }
    }
    if (prompt.size() < 2U) return 0;
    if (resident_mode(request)) {
        std::uint64_t rows = 0;
        try {
            if (candidate) rows = backend_.restore(lane, prompt);
        } catch (...) {
            ++stats_.restore_failed;
            throw;
        }
        if (rows > candidate) throw std::logic_error("cohort resident restore exceeded its certified prefix");
        if (rows == 0U) {
            ++stats_.misses;
            if (candidate) ++stats_.restore_declined;
            return 0;
        }
        store_.reserve_consumed(handle, rows);
        store_.append_consumed(handle, std::span(prompt).first(static_cast<std::size_t>(rows)));
        ++stats_.hits;
        ++stats_.resident_hits;
        stats_.restored_rows += rows;
        if (rows > retained_prompt) {
            resident_[lane].restored_reply = rows - retained_prompt;
            ++stats_.resident_reply_hits;
            stats_.resident_reply_rows += rows - retained_prompt;
        }
        return rows;
    }
    std::shared_ptr<const session::PrefixSnapshot> hit;
    const bool turn = static_cast<bool>(request.turn);
    std::uint64_t rows = 0;
    if (turn && turn_mode() && request.turn->metadata.known()) {
        const auto align = std::max<std::uint64_t>(backend_.lane_restore_alignment(), 1U);
        if (!retention_.fixed_prefill_row_bytes) {
            hit = cache_.lookup_turn(prompt, retention_.identity, request.turn->metadata);
            if (hit && hit->state.tokens.size() % align != 0U) hit = {};
            if (hit) rows = hit->state.tokens.size();
        }
        if (!hit && (retention_.fixed_prefill_row_bytes || backend_.decode_rows_reusable())) {
            // A re-rendered turn can share only a prefix. A fixed positional
            // image may include a matching reply that was never prefilled.
            auto [partial, shared] = cache_.lookup_turn_prefix(prompt, retention_.identity, request.turn->metadata);
            if (partial && retention_.fixed_prefill_row_bytes)
                shared = std::min(shared, backend_.lane_prefill_rows(partial->state.ranks.front()));
            rows = CohortPrefillPrefix::aligned(shared, align);
            hit = std::move(partial);
        }
    } else if (!turn && prompt_mode()) {
        hit = cache_.lookup(prompt, retention_.identity, key);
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
        // the lease is poisoned and the backend lane unusable: the request fails, retire releases both
        ++stats_.restore_failed;
        throw std::runtime_error(std::string("cohort lane restore failed: ") + ex.what());
    }
    if (!restored) {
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
    snap->identity = retention_.identity;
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
        if (const auto width = retention_.fixed_prefill_row_bytes) {
            const auto rows = CohortPrefillPrefix::aligned(committed.size(), backend_.lane_restore_alignment());
            if (!rows || rows > UINT64_MAX / width ||
                !cache_.can_admit_prompt(retention_.identity, rows, rows * width)) return;
            committed = committed.first(static_cast<std::size_t>(rows));
        }
        if (cache_.admit(capture(lane, committed))) ++stats_.checkpoints;
    } catch (...) {
        ++stats_.capture_failed;
    }
}

void CohortLaneStore::retire(std::uint32_t lane, const CohortRequest& request,
                             std::span<const std::uint32_t> committed, bool complete) noexcept {
    forget_resident(lane);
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
                    backend_.capture(lane, committed.first(static_cast<std::size_t>(rows)));
                    resident_[lane].prompt_rows = std::min<std::uint64_t>(prompt_rows, rows);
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
                    snap->turn = turn.metadata;
                    if (cache_.admit(std::move(snap), &credit)) ++stats_.turn_admitted;
                    else ++stats_.turn_refused;
                } else {
                    ++stats_.turn_refused;
                }
            } else if (!retention_.fixed_prefill_row_bytes && backend_.decode_rows_reusable() && !request.turn && prompt_mode() &&
                       !(leaf_retained_[lane] && committed.size() == request.prompt.size())) {
                if (cache_.admit(capture(lane, committed))) ++stats_.terminal_kept;
            }
        }
    } catch (...) {
        ++stats_.capture_failed;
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
std::string turn_layout(const session::Identity& id, const session::TurnMetadata& turn) {
    // every field that decides whether a saved turn may be restored here (identity, then the turn's own metadata)
    return "cohort-lane-store-turn/v1|" + id.model + "|" + id.profile + "|" + id.state_format + "|" +
           std::to_string(id.ranks) + "|" + turn.conversation + "|" + turn.template_id + "|" + turn.topology;
}
} // namespace

bool CohortLaneStore::save_turn(const CohortTurn& turn, const std::string& directory) {
    if (!turn_mode() || !turn.metadata.known() || !backend_.lane_state_files()) return false;
    const auto snap = cache_.latest_turn(retention_.identity, turn.metadata);
    if (!snap || snap->state.ranks.size() != 1U) return false;
    session::checkpoint_io::create_directories(directory, true);
    backend_.save_lane_state(snap->state.ranks.front(), directory + "/lane");
    session::state_image::Image image;
    image.layout = turn_layout(retention_.identity, turn.metadata);
    image.position = snap->state.consumed;
    image.tokens = snap->state.tokens;
    const auto encoded = session::state_image::encode(image);
    session::checkpoint_io::atomic_write(directory + "/turn", encoded);  // last: a turn file names a complete lane file
    return true;
}

bool CohortLaneStore::load_turn(const CohortTurn& turn, const std::string& directory) {
    if (!turn_mode() || !turn.metadata.known() || !backend_.lane_state_files()) return false;
    std::vector<std::uint8_t> raw;
    session::checkpoint_io::read(directory + "/turn", raw, session::checkpoint_io::DirectIo::buffered, false);
    auto image = session::state_image::decode(std::as_bytes(std::span(raw)), turn_layout(retention_.identity, turn.metadata));
    if (image.position != image.tokens.size() || image.tokens.empty() || !image.regions.empty())
        throw std::runtime_error("cohort lane store: saved turn frontier and tokens disagree");
    const auto bound = turn_bound(retention_, turn, image.tokens.size());
    if (!bound) {
        ++stats_.turn_refused;
        return false;
    }
    auto credit = cache_.reserve_turn(retention_.identity, turn.metadata, image.tokens.size(), bound);
    if (!credit) {
        ++stats_.turn_refused;
        return false;
    }
    std::vector<session::RankState> ranks;
    ranks.push_back(backend_.load_lane_state(directory + "/lane"));
    if (ranks.front().bytes > bound || (retention_.fixed_prefill_row_bytes && ranks.front().bytes != bound))
        throw std::runtime_error("cohort lane store: saved turn exceeds its bound or has the wrong row count");
    auto snap = std::make_shared<session::PrefixSnapshot>();
    snap->identity = retention_.identity;
    snap->state = store_.adopt_prompt(std::move(image.tokens), std::move(ranks));
    snap->attention_frontier = snap->recurrent_frontier = snap->state.consumed;
    snap->turn = turn.metadata;
    if (!cache_.admit(std::move(snap), &credit)) {
        ++stats_.turn_refused;
        return false;
    }
    ++stats_.turn_admitted;
    return true;
}

bool CohortLaneStore::unpin(const std::string& keep) { return cache_.unpin(keep); }

CohortLaneStoreStats CohortLaneStore::stats() const noexcept {
    auto s = stats_;
    s.entries = cache_.size();
    s.bytes = cache_.bytes();
    return s;
}

} // namespace strix::serve
