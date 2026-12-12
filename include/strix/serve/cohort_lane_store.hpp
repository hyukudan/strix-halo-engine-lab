#pragma once
// The shared KV home of a cohort (CohortLaneHome): named sessions, retained prompt prefixes, progress checkpoints and
// complete-turn snapshots for every engine on the shared serving trunk (CohortDecoder / CohortSession).
//
// Storage is the session layer's: one session::KvStore of the cohort's lanes whose hooks reach the backend's
// lane state (CohortBackend::capture_lane / restore_lane), and one session::PrefixCache (prefix entries, sealed
// complete-turn entries, protected `keep` names) under the shared host budget (PrefixStateCache). Snapshots are
// store-issued (sealed), immutable, and never installed into a lane except whole: a declined restore leaves the lane
// fresh, a throwing one poisons only that lease until the lane retires.
//
// What is kept (the same rules as the session runtime's generic owner):
// - prompt mode (policy.completed_turns false): a progress checkpoint when a lane's prompt rows are all read (before
//   any decode row), and, when the backend's decode rows are bitwise prefill rows (decode_rows_reusable), the
//   finished request's prompt + reply. A later prompt restores the longest retained prefix that leaves its last token.
// - turn mode (policy.completed_turns true, a bounded LRU budget): a request naming a turn (CohortRequest::turn) that
//   ends complete keeps its whole committed state, sealed with its turn metadata, and only a request naming the SAME
//   conversation / template / topology restores it. An owner can opt into ordinary prompt prefixes under the same budget.
// Requests with reuse = false never restore; retain = false never capture.
#include "strix/serve/cohort_decode.hpp"
#include "strix/session/kv.hpp"
#include "strix/session/prefix_cache.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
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
};

struct CohortLaneStoreStats {
    std::uint64_t entries = 0, bytes = 0;
    std::uint64_t hits = 0, misses = 0, restored_rows = 0, turn_hits = 0;
    std::uint64_t checkpoints = 0, terminal_kept = 0, turn_admitted = 0, turn_refused = 0;
    std::uint64_t capture_failed = 0, restore_declined = 0, restore_failed = 0;
    std::uint64_t resident_hits = 0, resident_reply_hits = 0, resident_reply_rows = 0;
    std::uint64_t leaf_hits = 0, leaves_kept = 0;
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
    void forget_resident(std::uint32_t lane) noexcept override;
    void prompt_read(std::uint32_t lane, const CohortRequest& request,
                     std::span<const std::uint32_t> committed) noexcept override;
    void retire(std::uint32_t lane, const CohortRequest& request, std::span<const std::uint32_t> committed,
                bool complete) noexcept override;

    // A borrowed read of a live lane holding `rows` committed rows (CohortBackend::capture_lane, purpose view), valid
    // until the decoder's next step. Throws std::invalid_argument for a lane with no request.
    [[nodiscard]] session::RankState view(std::uint32_t lane, std::uint64_t rows) const;
    // The retained complete turn a prompt of this named session would restore (null = none). Read only.
    [[nodiscard]] std::shared_ptr<const session::PrefixSnapshot> named(std::span<const std::uint32_t> prompt,
                                                                       const CohortTurn& turn) const;
    // Disk tier (the session command line's save / load, one body for every engine): save_turn writes the newest kept
    // turn of this conversation to `directory` (directory/turn: identity, turn metadata and token history as a
    // strix-state-image with checksums; directory/lane: the backend's share(s), CohortBackend::save_lane_state).
    // false = no such turn or the backend writes no lane files. load_turn reads them back, checks the identity and
    // metadata against this home's and admits the turn as if it had just ended here (false = refused by the budget).
    // A wrong identity / metadata, a corrupt or short file throws std::runtime_error and admits nothing.
    bool save_turn(const CohortTurn& turn, const std::string& directory);
    bool load_turn(const CohortTurn& turn, const std::string& directory);
    // Removes the protection of a kept name (the entry stays until evicted). False = no such name.
    bool unpin(const std::string& keep);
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

    CohortBackend& backend_;
    CohortRetention retention_;
    std::vector<session::KvHandle> lane_handle_;  // per backend lane: its lease while a request holds the lane
    std::vector<std::uint32_t> slot_lane_;        // per store slot: the backend lane of its live lease
    struct ResidentLane {
        std::uint64_t prompt_rows = 0; // zero means no recorded capture
        std::uint64_t restored_reply = 0;
    };
    std::vector<ResidentLane> resident_;
    std::vector<unsigned char> leaf_retained_;
    std::uint64_t capture_rows_ = 0, restore_rows_ = 0;  // rows of the hook call in progress
    session::KvStore store_;
    session::PrefixCache cache_;
    CohortLaneStoreStats stats_{};
};

} // namespace strix::serve
