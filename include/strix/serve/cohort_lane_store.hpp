#pragma once
// The shared KV home of a cohort (CohortLaneHome): named sessions, retained prompt prefixes, progress checkpoints and
// complete-turn snapshots for every engine on the shared serving trunk (CohortDecoder / CohortSession).
//
// Storage is the session layer's: one session::KvStore of the cohort's lanes whose hooks reach the backend's
// lane state (CohortBackend::capture_lane / restore_lane), and one session::PrefixCache (prefix entries, sealed
// complete-turn entries, protected `keep` names) under the shared host budget (PrefixStateCache). Snapshots are
// store-issued (sealed) and immutable. Restoring a certified prefix is atomic.
// A decline leaves the lane fresh. An exception poisons only the current lease.
//
// What is kept (the same rules as the session runtime's generic owner):
// - prompt mode (policy.completed_turns false): a progress checkpoint when a lane's prompt rows are all read (before
//   any decode row), and, when the backend's decode rows are bitwise prefill rows (decode_rows_reusable), the
//   finished request's prompt + reply. A later prompt restores the longest retained prefix that leaves its last token.
// - turn mode (policy.completed_turns true, a bounded LRU budget): a request naming a turn (CohortRequest::turn) that
//   ends complete keeps its whole committed state, sealed with its turn metadata, and only a request naming the SAME
//   conversation / template / topology restores it. An owner can opt into ordinary prompt prefixes under the same budget.
// Requests with reuse = false never restore; retain = false never capture.
#include "strix/serve/api.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/session/kv.hpp"
#include "strix/session/prefix_cache.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace strix::serve {

// Named session of one request (CohortRequest::turn).
struct CohortTurn {
    session::TurnMetadata metadata;      // conversation, template, topology; keep = optional protected name
    std::uint64_t max_state_bytes = 0;   // declared bound of the retained lane state (0 = never retained)
};

// Retention of one cohort. identity.known() == false (the default) = off: the decoder makes the round-1 calls.
struct CohortRetention {
    session::Identity identity;          // model / profile / physical state format; ranks counts logical payloads
    session::Policy policy;              // bounds of the home; leave_one_token is forced on
    std::shared_ptr<PrefixStateCache> owner = {};  // shared host budget across owners (null = a private one)
    // Ordinary requests may reuse physical rows in the free lane where the backend retained them. Conversation
    // mode offers committed reply inputs too. The backend certifies the reusable frontier (and a pair mirrors
    // capture/restore on its follower). Named requests use their isolated snapshots under completed_turns.
    // The resident index is bounded by the number of lanes. The entry and byte budgets govern immutable snapshots.
    enum class Resident { disabled, prompt, conversation };
    Resident resident = Resident::disabled;
    bool prefixes_with_turns = false;  // ordinary and named snapshots share the strict turn budget
    // Opt in for fixed-size positional state. Ordinary checkpoints export aligned
    // prefill prefixes. A named turn keeps the whole history, but only the
    // backend-certified leading prefill rows may be restored.
    std::uint64_t fixed_prefill_row_bytes = 0;
    // Opt-in disk directory for persistent system/tools root checkpoints
    // (gated by STRIX_SERVE_DISK_ROOT_CACHE=1; optional env fallback STRIX_SERVE_DISK_ROOT_DIR).
    std::string disk_root_dir = {};
    // Byte quota for disk_root_dir (0 = consult STRIX_SERVE_DISK_ROOT_MAX_MB, default 4096 MiB).
    std::uint64_t disk_root_max_bytes = 0;
    // Byte cap for snapshots queued for async disk-root persistence (0 = min(512 MiB, policy.max_bytes)).
    std::uint64_t disk_root_max_pending_bytes = 0;
};

// A positional slot's last prefill. Decode/verify advance the live position
// independently and can never extend this provenance. The engine supplies the
// numerical regime of the original request, including on a suffix restart.
class CohortPrefillPrefix {
public:
    void reset(std::uint64_t rows, std::uint32_t regime) {
        ids_.clear();
        written_ = rows;
        regime_ = regime;
    }
    void capture(std::span<const std::uint32_t> committed, std::uint64_t alignment) {
        const auto n = aligned(std::min<std::uint64_t>(written_, committed.size()), alignment);
        const auto prefix = committed.first(static_cast<std::size_t>(n));
        ids_.assign(prefix.begin(), prefix.end());
    }
    [[nodiscard]] std::uint64_t match(std::span<const std::uint32_t> prompt, std::uint64_t alignment,
                                      std::uint32_t regime, bool needs_prompt_taps) const noexcept {
        if (alignment == 0U || needs_prompt_taps || regime != regime_ || prompt.size() < 2U) return 0U;
        const auto limit = std::min(ids_.size(), prompt.size() - 1U);
        std::size_t n = 0;
        while (n < limit && ids_[n] == prompt[n]) ++n;
        return aligned(n, alignment);
    }
    [[nodiscard]] std::uint64_t written() const noexcept { return written_; }
    [[nodiscard]] std::uint32_t regime() const noexcept { return regime_; }
    [[nodiscard]] static constexpr std::uint64_t aligned(std::uint64_t rows, std::uint64_t alignment) noexcept {
        return alignment ? rows - rows % alignment : 0U;
    }

private:
    std::vector<std::uint32_t> ids_;
    std::uint64_t written_ = 0;
    std::uint32_t regime_ = 0;
};

// A named byte string saved with a turn and returned by its load (the command line's token history). The name is
// 1..64 characters of [A-Za-z0-9_-].
struct CohortTurnAttachment {
    std::string name;
    std::vector<std::byte> bytes;
};

struct CohortLaneStoreStats {
    std::uint64_t entries = 0, bytes = 0;
    std::uint64_t hits = 0, misses = 0, restored_rows = 0, turn_hits = 0;
    std::uint64_t checkpoints = 0, terminal_kept = 0, turn_admitted = 0, turn_refused = 0;
    std::uint64_t capture_failed = 0, restore_declined = 0, restore_failed = 0;
    std::uint64_t resident_hits = 0, resident_reply_hits = 0, resident_reply_rows = 0;
    std::uint64_t leaf_hits = 0, leaves_kept = 0;
    std::uint64_t disk_roots_saved = 0, disk_roots_loaded = 0, disk_roots_rejected = 0, disk_roots_evicted = 0;
};

class CohortLaneStore final : public CohortLaneHome {
public:
    // One logical payload per lane. A paired backend can expose an opaque payload that owns both rank shares.
    // Snapshot retention needs lane state support. Resident-only retention uses the positional backend hooks.
    CohortLaneStore(CohortBackend& backend, CohortRetention retention);
    ~CohortLaneStore() override;
    CohortLaneStore(const CohortLaneStore&) = delete;
    CohortLaneStore& operator=(const CohortLaneStore&) = delete;

    std::uint64_t admit(std::uint32_t lane, const CohortRequest& request) override;
    std::uint64_t admit_with_leaf(std::uint32_t, const CohortRequest&, const session::PromptLeafKey&,
                                  std::shared_ptr<const session::PromptLeaf>&) override;
    void prompt_leaf(std::uint32_t, const CohortRequest&, std::span<const std::uint32_t>,
                     std::shared_ptr<const session::PromptLeaf>) noexcept override;
    [[nodiscard]] std::uint64_t resident_prefix_rows(std::uint32_t lane, const CohortRequest& request) const noexcept override;
    [[nodiscard]] std::uint64_t restored_reply_rows(std::uint32_t lane) const noexcept override;
    [[nodiscard]] std::uint64_t aligned_capture_boundary(const CohortRequest& request,
                                                         std::uint64_t prompt_start) const noexcept override;
    void forget_resident(std::uint32_t lane) noexcept override;
    [[nodiscard]] bool supports_root_checkpoint() const noexcept override {
        return prompt_mode() && retention_.policy.store;
    }
    [[nodiscard]] CohortCacheStats cache_stats() const noexcept override {
        const auto s = stats();
        const auto miss_declined = std::min(s.misses, s.restore_declined);
        return {
            .entries = s.entries,
            .bytes = s.bytes,
            .hits = s.hits,
            .misses = s.misses,
            .restored_rows = s.restored_rows,
            .capture_failed = s.capture_failed,
            .restore_declined = s.restore_declined,
            .restore_failed = s.restore_failed,
            .miss_no_match = s.misses - miss_declined,
            .miss_ineligible = 0U,
            .miss_declined = miss_declined,
            .miss_failed = s.restore_failed,
        };
    }
    void prompt_read(std::uint32_t lane, const CohortRequest& request,
                     std::span<const std::uint32_t> committed) noexcept override;
    [[nodiscard]] bool supports_prompt_checkpoints() const noexcept override {
        return prompt_mode() && retention_.policy.store;
    }
    void retire(std::uint32_t lane, const CohortRequest& request, std::span<const std::uint32_t> committed,
                bool complete) noexcept override;

    // A borrowed read of a live lane holding `rows` committed rows (CohortBackend::capture_lane, purpose view), valid
    // until the decoder's next step. Throws std::invalid_argument for a lane with no request.
    [[nodiscard]] session::RankState view(std::uint32_t lane, std::uint64_t rows) const;
    // The retained complete turn a prompt of this named session would restore (null = none). Read only.
    [[nodiscard]] std::shared_ptr<const session::PrefixSnapshot> named(std::span<const std::uint32_t> prompt,
                                                                       const CohortTurn& turn) const;
    // Disk tier (the session command line's save / load, one body for every engine). A saved turn is one generation:
    //   directory/gen-<token>/turn          identity, turn metadata, the generation token and the token history
    //   directory/gen-<token>/lane[.r<N>]   the backend's share(s), CohortBackend::save_lane_state
    //   directory/gen-<token>/attachment.<name>
    //   directory/manifest                  the generation token and the size and fnv-64 of every file this rank wrote
    // save_turn writes a new generation beside the published one, then publishes the manifest atomically: that
    // replacement is the only step that changes what load_turn sees, so a save that fails or is interrupted leaves
    // the previous turn, its lane state and its attachments intact. Older generations are removed after the
    // publication. false = no such turn or the backend writes no lane files.
    // load_turn reads the manifest, checks the identity and metadata against this home's, checks every file of the
    // named generation against its recorded size and digest, and admits the turn as if it had just ended here
    // (false = refused by the budget). A wrong identity / metadata, a file of another generation, a corrupt or short
    // file, or a directory saved without a manifest throws std::runtime_error and admits nothing. A pair's rank 1
    // share lives on rank 1's disk under the same generation path; rank 0 publishes only after rank 1 wrote it.
    bool save_turn(const CohortTurn& turn, const std::string& directory,
                   std::span<const CohortTurnAttachment> attachments = {});
    bool load_turn(const CohortTurn& turn, const std::string& directory,
                   std::vector<CohortTurnAttachment>* attachments = nullptr);
    // Removes the protection of a kept name (the entry stays until evicted). False = no such name.
    bool unpin(const std::string& keep);
    // Manually purges cached prefixes matching `prompt` (advancing eviction telemetry when any are removed).
    std::size_t purge_prefixes(std::span<const std::uint32_t> prompt) noexcept;
    // Manually drops all cached prefixes and resident lane records, publishing full_invalidation when non-empty.
    std::size_t invalidate_prefix_cache() noexcept;
    // Thread-safe snapshot of prefix-cache eviction telemetry for /api/status (`ApiConfig::prefix_cache_provider`).
    static constexpr std::size_t kMaxEvictedChains = 256U;
    static constexpr std::size_t kMaxEvictedDigests = 64U;
    [[nodiscard]] PrefixCacheEvictionStatus prefix_cache_eviction_status() const;
    // Returns a thread-safe provider callback bound to this store for `ApiConfig::prefix_cache_provider`.
    // This CohortLaneStore must outlive any ApiService invoking the returned callback.
    [[nodiscard]] std::function<std::optional<PrefixCacheEvictionStatus>()> make_prefix_cache_provider() const;
    // Waits until all queued background disk-root saves have completed (no-op when synchronous or idle).
    void flush_disk_roots() noexcept;
    [[nodiscard]] CohortLaneStoreStats stats() const noexcept;
    [[nodiscard]] const session::Identity& identity() const noexcept { return retention_.identity; }

private:
    std::uint64_t admit_impl(std::uint32_t, const CohortRequest&, const session::PromptLeafKey*,
                             std::shared_ptr<const session::PromptLeaf>*);
    [[nodiscard]] bool prompt_mode() const noexcept;
    [[nodiscard]] bool turn_mode() const noexcept;
    [[nodiscard]] bool resident_mode(const CohortRequest&) const noexcept;
    [[nodiscard]] std::uint32_t lane_of(session::KvHandle handle) const;
    [[nodiscard]] session::KvHandle handle_of(std::uint32_t lane) const;
    void sync(session::KvHandle handle, std::span<const std::uint32_t> committed);
    [[nodiscard]] std::shared_ptr<session::PrefixSnapshot> capture(std::uint32_t lane,
                                                                   std::span<const std::uint32_t> committed);
    void release(std::uint32_t lane) noexcept;
    [[nodiscard]] session::Hooks hooks();
    struct DiskRootSaveJob {
        std::shared_ptr<const session::PrefixSnapshot> snap;
        std::string contract;
        std::string prefix_hash;
        std::string entry_dir;
        std::string layout;
        std::uint64_t bytes = 0;
    };
    void save_disk_root(std::shared_ptr<const session::PrefixSnapshot> snap, std::string_view cache_template,
                        const session::PromptLeafKey* leaf_key) noexcept;
    void execute_disk_root_save(const DiskRootSaveJob& job) noexcept;
    void gc_disk_roots(std::string_view keep_prefix_hash) noexcept;
    void disk_writer_loop() noexcept;
    void stop_disk_writer() noexcept;
    void remember_leaf_root_ram(const std::string& prefix_hash,
                                const std::shared_ptr<const session::PrefixSnapshot>& snap) noexcept;
    [[nodiscard]] std::shared_ptr<const session::PrefixSnapshot> load_disk_root(
        std::span<const std::uint32_t> prompt, std::uint32_t stable_prefix,
        std::string_view cache_template, const session::PromptLeafKey* leaf_key,
        std::string* out_prefix_hash = nullptr,
        std::span<const std::uint64_t> route_chains = {},
        bool route_chains_tracked = false) noexcept;
    void on_cache_evictions(std::span<const std::shared_ptr<const PrefixCacheCheckpoint>> victims,
                            bool explicit_remove) noexcept;
    void record_resident_eviction(std::span<const std::uint64_t> route_chains,
                                  bool route_chains_tracked,
                                  std::uint64_t token_digest) noexcept;

    CohortBackend& backend_;
    CohortRetention retention_;
    std::string disk_root_dir_;
    bool disk_root_enabled_ = false;
    bool disk_root_async_ = false;
    std::uint64_t disk_root_max_bytes_ = 0;
    std::uint64_t disk_root_max_pending_bytes_ = 0;
    mutable std::mutex disk_root_mutex_;
    std::set<std::string> disk_root_repair_;  // prefix hashes that failed/refused load and must not skip save
    std::deque<DiskRootSaveJob> disk_writer_queue_;
    std::uint64_t disk_writer_pending_bytes_ = 0;
    std::string disk_writer_active_hash_;
    bool disk_writer_stop_ = false;
    bool disk_writer_active_ = false;
    std::condition_variable disk_writer_cv_;
    std::condition_variable disk_writer_idle_cv_;
    std::thread disk_writer_thread_;
    std::atomic<std::uint64_t> disk_roots_saved_{0};
    std::atomic<std::uint64_t> disk_roots_evicted_{0};
    std::vector<std::optional<session::PromptLeafKey>> lane_leaf_key_;  // active request's leaf key per lane
    std::map<std::string, std::weak_ptr<const session::PrefixSnapshot>> leaf_root_ram_;  // scoped prefix_hash -> RAM lease
    std::vector<session::KvHandle> lane_handle_;  // per backend lane: its lease while a request holds the lane
    std::vector<std::uint32_t> slot_lane_;        // per store slot: the backend lane of its live lease
    struct ResidentEvictionRecord {
        std::uint64_t prompt_rows = 0;
        std::uint64_t restored_rows = 0;
        std::vector<std::uint64_t> route_chains = {};
        bool route_chains_tracked = false;
        std::uint64_t token_digest = 0;
    };
    struct ResidentLane {
        std::uint64_t prompt_rows = 0; // zero means no recorded capture
        std::uint64_t restored_reply = 0;
        std::vector<std::uint64_t> route_chains = {};
        bool route_chains_tracked = false;
        std::uint64_t token_digest = 0;
        std::optional<ResidentEvictionRecord> active_prev = {};
    };
    std::vector<ResidentLane> resident_;
    std::vector<unsigned char> leaf_retained_;
    std::uint64_t capture_rows_ = 0, restore_rows_ = 0;  // rows of the hook call in progress
    mutable std::mutex eviction_mutex_;
    PrefixCacheEvictionStatus eviction_status_{};
    session::KvStore store_;
    session::PrefixCache cache_;
    CohortLaneStoreStats stats_{};
};

} // namespace strix::serve
