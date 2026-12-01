#pragma once

#include "strix/serve/short_first.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Which waiting short prompts share ONE device prefill pass.
//
// A short prompt's device prefill is mostly a fixed cost: one pass over the layers reads every weight matrix (and
// every routed expert it touches) whole however few rows it carries, plus one pair exchange per layer. N short
// prompts admitted together therefore pay that pass once instead of N times when their rows run as one group pass
// (rows concatenated, stateless work once over all rows, attention / caches / carries per member).
//
// The rule is pure scheduling over prompts that are ready now; it never holds a prompt to wait for company:
//   - the oldest waiting candidate is always in (a lone prompt runs exactly as today);
//   - the next candidates in arrival order join while the group stays within max_members, max_rows, the decode-gap
//     budget (a + b x summed rows <= gap_budget_ms) and the first member's route class; the first candidate that
//     does not fit ends the group (unless the cohort opts into bounded route lookahead);
//   - only short prompts (rows < short_rows) group; a longer first candidate runs alone.
// Exactness (R1): route_class is what the engine would select for that prompt ALONE (every row-count threshold
// evaluated on the member's own rows). The group pass runs with that class forced, never re-selected from the
// group's row total, so each member gets the kernels and bits of its solo run.
// The caller only offers candidates that may group: no prefix-cache resume, not mid-prefill.
namespace strix::serve {

struct GroupCandidate {
    std::uint64_t id = 0;            // the caller's handle (slot, request id)
    std::uint32_t rows = 0;          // prompt rows this prefill runs
    std::uint64_t arrival_seq = 0;   // admission order; candidates are passed oldest first
    std::uint32_t route_class = 0;   // engine route class for this prompt alone (R1)
    // provided embedding rows (an image prompt): a group pass carries only token ids today (no per-member embedding
    // frame nor resolution), so such a prompt runs alone and ends the company (kGroupImageDecline)
    bool image_rows = false;
    unsigned overtakes = 0;
};
inline constexpr const char* kGroupImageDecline = "image rows not supported in groups";

struct PrefillGroupCost {
    double a_ms = 0.0;   // fixed ms of one pass
    double b_ms = 0.0;   // ms per row
    [[nodiscard]] constexpr double ms(std::uint64_t rows) const noexcept { return a_ms + b_ms * static_cast<double>(rows); }
};

// Physical limits supplied by the execution owner, after resolving its options.
// local_rows bounds either rank: every member restarts window ownership at rank 0.
struct PrefillGroupCapacity {
    std::uint64_t members = std::numeric_limits<std::uint32_t>::max();
    std::uint64_t rows = std::numeric_limits<std::uint32_t>::max();
    std::uint64_t member_rows = std::numeric_limits<std::uint32_t>::max();
    std::uint64_t windows = std::numeric_limits<std::uint32_t>::max();
    std::uint64_t local_rows = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t window_rows = 1;
    std::uint32_t split_class_mask = 0;
    std::uint32_t rejected_class_mask = 0;
    const char* reason = "eligible-routes-only";
    bool fast = false;  // the owner runs non-exact levers (a FAST profile): see qualify_fast
    // Sub-passes one group work may run (default 1: the group is one pass). With passes > 1 the scheduler offers a group
    // up to passes x one slice unit of rows while no lane decodes (a burst of waiting prompts then starts decoding
    // together); beside a decoding lane the group stays within one slice unit (and the priced gap). The owner splits the
    // members into its sub-passes; `rows` still bounds the whole group.
    std::uint32_t passes = 1;
    // An independent group window can exceed the solo slice during burst admission.
    // Once a lane has run decode, the ordinary decode-side prompt budget applies.
    std::uint32_t burst_rows = 0;

    [[nodiscard]] bool accepts(std::uint32_t route) const noexcept {
        return members >= 2U && window_rows != 0U && (route & rejected_class_mask) == 0U;
    }
    [[nodiscard]] std::uint64_t window_count(std::uint32_t n) const noexcept {
        return window_rows == 0U ? 0U : (std::uint64_t{n} + window_rows - 1U) / window_rows;
    }
    [[nodiscard]] std::uint64_t local_count(std::uint32_t n, std::uint32_t route) const noexcept {
        if ((route & split_class_mask) == 0U || window_rows == 0U) return n;
        const std::uint64_t pair = 2ULL * window_rows;
        return n / pair * window_rows + std::min<std::uint64_t>(n % pair, window_rows);
    }
};

struct PrefillGroupPolicy {
    enum class Mode : std::uint8_t { automatic, off };
    static constexpr std::uint32_t kDefaultMaxMembers = 8;
    static constexpr std::uint32_t kDefaultMaxRows = 512;
    static constexpr std::uint32_t kDefaultShortRows = 64;

    Mode mode = Mode::automatic;
    std::uint32_t max_members = kDefaultMaxMembers;
    std::uint32_t max_rows = kDefaultMaxRows;      // summed rows of one group pass
    std::uint32_t short_rows = kDefaultShortRows;  // the family's short limit: only rows < short_rows group
    bool explicit_mode = false;                    // STRIX_SERVE_PREFILL_GROUP was set (auto or 0)
    bool explicit_rows = false;                    // STRIX_SERVE_PREFILL_GROUP_ROWS was set (sized_to_pass keeps it)
    std::uint32_t route_lookahead = 0;              // how many differently routed followers may be bypassed

    [[nodiscard]] constexpr bool groups() const noexcept { return mode == Mode::automatic && max_members > 1U && short_rows > 1U; }
    [[nodiscard]] constexpr const char* name() const noexcept { return mode == Mode::off ? "off" : "auto"; }
    [[nodiscard]] constexpr std::uint32_t storage_rows(std::uint32_t context) const noexcept {
        return groups() ? std::min({context, short_rows - 1U, max_rows}) : 0U;
    }
    // A shared scheduler whose owner runs one group pass over at most `pass_rows` rows (its device chunk) sizes the
    // limits from that pass instead of the short-prompt defaults: a pass sums up to pass_rows rows (max_rows, unless
    // STRIX_SERVE_PREFILL_GROUP_ROWS set it) and a member holds at most half of one pass (short_rows = pass_rows / 2 + 1),
    // so two prompts of equal length always share a pass while the per-member storage (storage_rows) stays half a pass.
    // A family limit that is already larger is kept; mode, members and the switch are unchanged.
    // Scheduling only: which prompts share a pass, never a member's bits (CohortBackend::prefill_group contract).
    [[nodiscard]] constexpr PrefillGroupPolicy sized_to_pass(std::uint32_t pass_rows) const noexcept {
        PrefillGroupPolicy p = *this;
        if (pass_rows < 2U) return p;
        if (!p.explicit_rows) p.max_rows = std::max(p.max_rows, pass_rows);
        p.short_rows = std::max(p.short_rows, pass_rows / 2U + 1U);
        return p;
    }
    [[nodiscard]] std::string describe() const {
        return std::string("prefill_group: ") + name() + " (members " + std::to_string(max_members) +
            ", rows " + std::to_string(max_rows) + ", short below " + std::to_string(short_rows) +
            "; " + (groups() ? "device eligibility/capacity pending" : "solo") + ")\n";
    }

    // STRIX_SERVE_PREFILL_GROUP = auto | 0 (off); STRIX_SERVE_PREFILL_GROUP_MEMBERS (2..64);
    // STRIX_SERVE_PREFILL_GROUP_ROWS (at least 1). `env(name)` returns the value or an empty string.
    // `family_default` is the mode when the switch is unset: a family keeps `off` until its receipts are measured.
    // short_rows is the family's limit and is set by the family, not by the environment.
    template <class Env>
    [[nodiscard]] static PrefillGroupPolicy from_env(Env env, Mode family_default = Mode::automatic,
                                                     std::uint32_t short_rows_limit = kDefaultShortRows) {
        PrefillGroupPolicy p;
        p.mode = family_default;
        p.short_rows = short_rows_limit;
        if (const std::string s = env("STRIX_SERVE_PREFILL_GROUP"); !s.empty()) {
            p.explicit_mode = true;
            if (s == "auto" || s == "1" || s == "on") p.mode = Mode::automatic;
            else if (s == "0" || s == "off") p.mode = Mode::off;
            else throw std::invalid_argument("STRIX_SERVE_PREFILL_GROUP is auto or 0, not '" + s + "'");
        }
        if (const std::string s = env("STRIX_SERVE_PREFILL_GROUP_MEMBERS"); !s.empty()) {
            const long long v = std::stoll(s);
            if (v < 2 || v > 64) throw std::invalid_argument("STRIX_SERVE_PREFILL_GROUP_MEMBERS must be 2..64");
            p.max_members = static_cast<std::uint32_t>(v);
        }
        if (const std::string s = env("STRIX_SERVE_PREFILL_GROUP_ROWS"); !s.empty()) {
            const long long v = std::stoll(s);
            if (v < 1 || v > (1LL << 30)) throw std::invalid_argument("STRIX_SERVE_PREFILL_GROUP_ROWS must be at least 1");
            p.max_rows = static_cast<std::uint32_t>(v);
            p.explicit_rows = true;
        }
        return p;
    }
};

// FAST qualification of a family's group pass (the identity fixture "every member of a FAST group == its solo FAST run",
// logits and state on every rank, passed on the family's nodes = fast_qualified). Until then a FAST capacity groups only
// under an explicit STRIX_SERVE_PREFILL_GROUP=auto and otherwise reports pending-group-fast-identity; an explicit 0 always
// wins. Exact capacities are unchanged.
[[nodiscard]] inline PrefillGroupCapacity qualify_fast(PrefillGroupCapacity cap, const PrefillGroupPolicy& policy, bool fast_qualified) noexcept {
    if (cap.fast && !fast_qualified && !policy.explicit_mode && cap.members >= 2U) {
        cap.members = 0U;
        cap.reason = "pending-group-fast-identity";
    }
    return cap;
}
// Accumulates one pass without changing any member's solo row count or route. Owners with already
// sliced prompts can use the same fit rule while walking their chosen admission order.
class PrefillGroupBudget {
public:
    PrefillGroupBudget() = default;
    PrefillGroupBudget(const GroupCandidate& first, const PrefillGroupCapacity& capacity)
        : rows_(first.rows), windows_(capacity.window_count(first.rows)),
          local_rows_(capacity.local_count(first.rows, first.route_class)), route_(first.route_class), members_(1),
          groupable_(!first.image_rows && first.rows != 0U && first.rows <= capacity.member_rows &&
                     capacity.accepts(first.route_class)) {}

    bool try_join(const GroupCandidate& member, const PrefillGroupCapacity& capacity,
                  const PrefillGroupCost& cost = {}, double gap_ms = std::numeric_limits<double>::infinity()) {
        if (!groupable_ || members_ >= capacity.members || member.image_rows || member.rows == 0U ||
            member.rows > capacity.member_rows || member.route_class != route_) return false;
        const auto rows = rows_ + member.rows;
        const auto windows = windows_ + capacity.window_count(member.rows);
        const auto local_rows = local_rows_ + capacity.local_count(member.rows, member.route_class);
        if (rows > capacity.rows || windows > capacity.windows || local_rows > capacity.local_rows ||
            !(cost.ms(rows) <= gap_ms)) return false;
        rows_ = rows;
        windows_ = windows;
        local_rows_ = local_rows;
        ++members_;
        return true;
    }

private:
    std::uint64_t rows_ = 0, windows_ = 0, local_rows_ = 0;
    std::uint32_t route_ = 0, members_ = 0;
    bool groupable_ = false;
};

// Members of the next prefill pass, as candidate ids in arrival order (empty only when there is no candidate).
//   candidates     prompts ready for their prefill now, oldest first (strictly increasing arrival_seq)
//   cost           the family's measured pass cost (a + b x rows)
//   gap_budget_ms  decode-gap budget left for this pass (the admit-first gap); +infinity when nothing decodes.
//                  It only limits company: the oldest prompt runs even when it alone exceeds the budget.
inline void plan_prefill_group(std::span<const GroupCandidate> candidates, const PrefillGroupPolicy& policy,
                               const PrefillGroupCost& cost, double gap_budget_ms, const PrefillGroupCapacity& capacity,
                               std::vector<std::uint64_t>& ids) {
    ids.clear();
    if (candidates.empty()) return;
    for (std::size_t i = 1; i < candidates.size(); ++i)
        if (candidates[i].arrival_seq <= candidates[i - 1].arrival_seq)
            throw std::invalid_argument("plan_prefill_group: candidates must be oldest first");
    const GroupCandidate& first = candidates.front();
    ids.push_back(first.id);
    if (!policy.groups() || first.image_rows || first.rows == 0U || first.rows >= policy.short_rows ||
        !capacity.accepts(first.route_class) || first.rows > capacity.member_rows) return;
    auto limit = capacity;
    limit.members = std::min<std::uint64_t>(policy.max_members, capacity.members);
    limit.rows = std::min<std::uint64_t>(policy.max_rows, capacity.rows);
    PrefillGroupBudget budget(first, limit);
    std::uint32_t bypassed = 0;
    for (std::size_t i = 1; i < candidates.size(); ++i) {
        const GroupCandidate& c = candidates[i];
        if (ids.size() >= limit.members) break;
        if (c.image_rows || c.rows == 0U || c.rows >= policy.short_rows || c.rows > capacity.member_rows) break;
        if (c.route_class != first.route_class) {
            if (bypassed == policy.route_lookahead || c.overtakes >= kMaxQueueOvertakes) break;
            ++bypassed;
            continue;
        }
        if (!budget.try_join(c, limit, cost, gap_budget_ms)) break;
        ids.push_back(c.id);
    }
}

[[nodiscard]] inline std::vector<std::uint64_t> plan_prefill_group(std::span<const GroupCandidate> candidates,
                                                                 const PrefillGroupPolicy& policy,
                                                                 const PrefillGroupCost& cost, double gap_budget_ms,
                                                                 const PrefillGroupCapacity& capacity = {}) {
    std::vector<std::uint64_t> ids;
    plan_prefill_group(candidates, policy, cost, gap_budget_ms, capacity, ids);
    return ids;
}

// The pair's common group limits. Each rank resolves its own policy (environment) and capacity (its device prefill's
// storage and options); the leader sends whole groups that the follower must hold. Both ranks exchange
// prefill_group_words() once after building their prefill, and the leader plans with agree_prefill_group(): the
// minimum of both (scheduling only: a smaller group never changes a member's bits), off when either is off.
inline constexpr std::size_t kPrefillGroupWords = 12;
[[nodiscard]] inline std::array<std::uint64_t, kPrefillGroupWords> prefill_group_words(const PrefillGroupPolicy& p,
                                                                                     const PrefillGroupCapacity& c) noexcept {
    return {p.mode == PrefillGroupPolicy::Mode::automatic ? 1U : 0U, p.max_members, p.max_rows, p.short_rows,
            c.members, c.rows, c.member_rows, c.windows, c.local_rows, c.window_rows, c.split_class_mask,
            c.rejected_class_mask};
}
struct PrefillGroupAgreement {
    PrefillGroupPolicy policy;
    PrefillGroupCapacity capacity;
};
[[nodiscard]] inline PrefillGroupAgreement agree_prefill_group(const PrefillGroupPolicy& p, const PrefillGroupCapacity& c,
                                                               const std::array<std::uint64_t, kPrefillGroupWords>& peer) noexcept {
    const auto u32 = [](std::uint64_t v) { return static_cast<std::uint32_t>(std::min<std::uint64_t>(v, std::numeric_limits<std::uint32_t>::max())); };
    PrefillGroupAgreement r{p, c};
    if (peer[0] == 0U) r.policy.mode = PrefillGroupPolicy::Mode::off;
    r.policy.max_members = std::min(p.max_members, u32(peer[1]));
    r.policy.max_rows = std::min(p.max_rows, u32(peer[2]));
    r.policy.short_rows = std::min(p.short_rows, u32(peer[3]));
    auto& k = r.capacity;
    k.members = std::min(c.members, peer[4]);
    k.rows = std::min(c.rows, peer[5]);
    k.member_rows = std::min(c.member_rows, peer[6]);
    k.windows = std::min(c.windows, peer[7]);
    k.local_rows = std::min(c.local_rows, peer[8]);
    k.split_class_mask = c.split_class_mask & u32(peer[10]);    // split only where both split: a larger local count
    k.rejected_class_mask = c.rejected_class_mask | u32(peer[11]);
    if (peer[9] != c.window_rows) k.members = 0U, k.reason = "window-rows-differ-between-ranks";
    else if (c.members >= 2U && peer[4] < 2U) k.reason = "peer-capacity";
    else if (k.members < c.members || k.rows < c.rows || k.member_rows < c.member_rows || k.windows < c.windows ||
             k.local_rows < c.local_rows || k.rejected_class_mask != c.rejected_class_mask ||
             k.split_class_mask != c.split_class_mask) k.reason = "pair-minimum";
    return r;
}

// ids are indices in the original arrival-ordered waiting queue. The selector
// already charged ids[0]; charge each actual companion, excluding selected owners.
template <class Container, class Skips>
void limit_prefill_overtakes(std::vector<std::uint64_t>& ids, Container& waiting, Skips skips) {
    for (std::size_t n = 1; n < ids.size(); ++n) {
        const auto selected = [&](std::size_t i) {
            return std::find(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(n), i) !=
                   ids.begin() + static_cast<std::ptrdiff_t>(n);
        };
        for (std::size_t i = 0; i < ids[n]; ++i)
            if (!selected(i) && skips(waiting[i]) >= kMaxQueueOvertakes) {
                ids.resize(n);
                return;
            }
        for (std::size_t i = 0; i < ids[n]; ++i)
            if (!selected(i)) ++skips(waiting[i]);
    }
}

}  // namespace strix::serve
