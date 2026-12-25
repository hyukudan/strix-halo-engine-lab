#include "strix/serve/replica_router.hpp"

#include "strix/serve/co_forward_policy.hpp"
#include "strix/serve/cluster_handoff.hpp"
#include "strix/serve/json.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace strix::serve {
namespace {

constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

std::uint64_t fnv(std::uint64_t h, std::string_view bytes) noexcept {
    for (const char c : bytes) { h ^= static_cast<unsigned char>(c); h *= kFnvPrime; }
    return h;
}

// Final avalanche (splitmix64) so table slots do not follow FNV's weak low bits. Never returns 0 (0 = empty slot).
std::uint64_t mix(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    x ^= x >> 31U;
    return x ? x : 1;
}

std::uint64_t reported_load(const ReplicaState& s) noexcept {
    const auto load = s.capacity.slots_busy + s.capacity.queue_depth;
    return load < s.capacity.slots_busy ? ~0ULL : load;
}

// Cap one estimate to 32 bits so the sum fits for any supported server's in-flight connection cap.
std::uint64_t estimated_work(const RouteRequest& request) noexcept {
    return std::clamp<std::uint64_t>(request.estimated_tokens, 1U, std::numeric_limits<std::uint32_t>::max());
}

// The prompt part of a request (its prefill phase), and the output it is expected to generate.
std::uint64_t prefill_work(const RouteRequest& request) noexcept {
    return std::clamp<std::uint64_t>(request.prompt_tokens ? request.prompt_tokens : request.estimated_tokens, 1U,
        std::numeric_limits<std::uint32_t>::max());
}

std::uint64_t generation_work(const RouteRequest& request, std::uint64_t unspecified) noexcept {
    if (request.prompt_tokens == 0U || request.estimated_tokens <= request.prompt_tokens) return unspecified;
    return std::min<std::uint64_t>(request.estimated_tokens - request.prompt_tokens, std::numeric_limits<std::uint32_t>::max());
}

std::uint64_t json_u64(const Json* value) {
    if (!value || !value->is_number()) return 0;
    const double d = value->as_double();
    return d <= 0 ? 0 : d >= 18446744073709549568.0 ? ~0ULL : static_cast<std::uint64_t>(d);
}

// Parse an exact unsigned 64-bit integer from JSON number source text or hex digest string
// ("0x<1..16 hex>" or 16-char bare hex), avoiding 53-bit double precision loss for 64-bit hashes.
std::optional<std::uint64_t> json_u64_exact(const Json& value) noexcept {
    if (value.is_number()) {
        const auto& src = value.number_source();
        if (src.empty() || src.front() == '-') return std::nullopt;
        std::uint64_t out = 0;
        const auto* begin = src.data();
        const auto* end = begin + src.size();
        const auto parsed = std::from_chars(begin, end, out, 10);
        if (parsed.ec == std::errc{} && parsed.ptr == end) return out;
        return std::nullopt;
    }
    if (value.is_string()) {
        std::string_view sv = value.as_string();
        bool has_prefix = false;
        if (sv.starts_with("0x") || sv.starts_with("0X")) {
            sv.remove_prefix(2U);
            has_prefix = true;
        }
        if (sv.empty() || sv.size() > 16U || (!has_prefix && sv.size() != 16U)) return std::nullopt;
        std::uint64_t out = 0;
        const auto* begin = sv.data();
        const auto* end = begin + sv.size();
        const auto parsed = std::from_chars(begin, end, out, 16);
        if (parsed.ec == std::errc{} && parsed.ptr == end) return out;
    }
    return std::nullopt;
}

// ---- media payloads in the routing key ----------------------------------------------------------------------------
// An inline image (a base64 data URL, or an Anthropic base64 source) is megabytes of text that a worker turns into a
// few hundred embedding rows. In the routing key it is replaced by a digest of its bytes, so the key keeps the
// identity of the image (equal images still share a prefix) without its length.

bool data_url(std::string_view s) noexcept {
    if (!s.starts_with("data:")) return false;
    const auto comma = s.find(',');
    return comma != std::string_view::npos && comma <= 256U && s.substr(0, comma).ends_with(";base64");
}

// A long string of base64 characters only (no space, no punctuation of text): a bare encoded payload.
bool opaque_payload(std::string_view s) noexcept {
    if (s.size() < 4096U) return false;
    for (const char c : s) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '+' || c == '/' ||
                        c == '=' || c == '-' || c == '_';
        if (!ok) return false;
    }
    return true;
}

void append_hex(std::string& out, std::uint64_t v) {
    static constexpr char digits[] = "0123456789abcdef";
    for (unsigned shift = 64U; shift != 0U; shift -= 4U) out.push_back(digits[(v >> (shift - 4U)) & 15U]);
}

// Two independent 64-bit FNV-1a chains (different offsets) and the byte count: a routing identity, not a security hash.
void append_media_digest(std::string& out, std::string_view payload) {
    std::uint64_t a = kFnvOffset, b = kFnvOffset ^ 0x9e3779b97f4a7c15ULL;
    for (const char c : payload) {
        const auto byte = static_cast<unsigned char>(c);
        a = (a ^ byte) * kFnvPrime;
        b = (b ^ static_cast<std::uint64_t>(byte + 0x100U)) * kFnvPrime;
    }
    std::string text = "strix-media:";
    append_hex(text, mix(a));
    append_hex(text, mix(b));
    text += ':';
    text += std::to_string(payload.size());
    append_json_string(out, text);
}

struct MediaCount {
    std::uint64_t inline_payloads = 0;  // replaced by a digest
    std::uint64_t remote_parts = 0;     // image parts that carry no inline payload (a remote URL, a file id)
};

bool image_part_type(std::string_view type) noexcept {
    return type == "image_url" || type == "input_image" || type == "image";
}

// Json::dump() of `v` with every inline media payload replaced by its digest. Bytes equal dump() when there is none.
void dump_route_key(const Json& v, std::string& out, MediaCount& media, unsigned depth = 0U) {
    if (v.is_string()) {
        if (!data_url(v.as_string()) && !opaque_payload(v.as_string())) { append_json_string(out, v.as_string()); return; }
        ++media.inline_payloads;
        append_media_digest(out, v.as_string());
        return;
    }
    if (depth >= 128U || (!v.is_array() && !v.is_object())) { out += v.dump(); return; }
    if (v.is_array()) {
        out.push_back('[');
        bool first = true;
        for (const Json& item : v.as_array()) {
            if (!first) out.push_back(',');
            first = false;
            dump_route_key(item, out, media, depth + 1U);
        }
        out.push_back(']');
        return;
    }
    const Json* type = v.find("type");
    const bool base64_source = type && type->is_string() && type->as_string() == "base64";
    const bool image_part = type && type->is_string() && image_part_type(type->as_string());
    const std::uint64_t before = media.inline_payloads;
    out.push_back('{');
    bool first = true;
    for (const auto& [name, member] : v.as_object()) {
        if (!first) out.push_back(',');
        first = false;
        append_json_string(out, name);
        out.push_back(':');
        if (base64_source && name == "data" && member.is_string()) {  // {"type":"base64","media_type":..,"data":..}
            ++media.inline_payloads;
            append_media_digest(out, member.as_string());
        } else {
            dump_route_key(member, out, media, depth + 1U);
        }
    }
    out.push_back('}');
    if (image_part && media.inline_payloads == before) ++media.remote_parts;
}

// Retain the full bytes for prefix affinity, but embedded image payloads are not text tokens.
std::size_t prompt_text_bytes(std::string_view prompt) {
    std::size_t bytes = prompt.size();
    for (std::size_t at = 0; (at = prompt.find("\"data:image/", at)) != std::string_view::npos;) {
        const auto end = prompt.find('"', at + 1U);
        if (end == std::string_view::npos) break;
        if (at == 0U || prompt[at - 1U] != '\\') bytes -= end - at - 1U;
        at = end + 1U;
    }
    return bytes;
}

} // namespace

bool cluster_members_compatible(const ClusterPolicy& policy, std::span<const ReplicaState> states) {
    if (!policy.memory_fit_single_node) {
        return states.size() == 1U && states.front().cluster.group.empty();
    }
    if (states.size() < 2U || states.size() > ReplicaRouter::kMaxReplicas) return false;
    // Enforce distinct non-empty worker_instance_id across ALL workers (not just within each group).
    for (std::size_t i = 0; i < states.size(); ++i) {
        if (states[i].worker_instance_id.empty()) continue;
        for (std::size_t j = i + 1; j < states.size(); ++j) {
            if (states[i].worker_instance_id == states[j].worker_instance_id) return false;
        }
    }
    // If any healthy worker publishes model_id, all healthy workers must match it.
    std::string_view common_model;
    for (const auto& s : states) {
        if (!s.healthy || s.model_id.empty()) continue;
        if (common_model.empty()) common_model = s.model_id;
        else if (s.model_id != common_model) return false;
    }
    if (!common_model.empty()) {
        for (const auto& s : states) {
            if (s.healthy && s.model_id != common_model) return false;
        }
    }
    const bool any_group = std::any_of(states.begin(), states.end(),
        [](const ReplicaState& s) { return !s.cluster.group.empty(); });
    if (!any_group) return true;

    // Validate each non-empty lockstep/TP group independently: every group must have
    // size >= 2, matching tier, non-empty matching execution_identity, non-empty distinct
    // worker_instance_id, and contiguous unique ranks 0..(size-1).
    std::vector<bool> visited(states.size(), false);
    for (std::size_t i = 0; i < states.size(); ++i) {
        if (visited[i] || states[i].cluster.group.empty()) continue;
        const auto& group = states[i].cluster.group;
        std::vector<std::size_t> members;
        for (std::size_t j = i; j < states.size(); ++j) {
            if (states[j].cluster.group == group) {
                visited[j] = true;
                members.push_back(j);
            }
        }
        if (members.size() < 2U) return false;
        const auto& group_exec = states[members.front()].execution_identity;
        if (group_exec.empty()) return false;
        std::uint64_t rank_mask = 0;
        for (const std::size_t m : members) {
            const auto& sa = states[m];
            if (sa.worker_instance_id.empty() || sa.execution_identity != group_exec) return false;
            if (sa.cluster.tier != policy.tier || sa.cluster.rank >= members.size()) return false;
            const std::uint64_t bit = 1ULL << sa.cluster.rank;
            if (rank_mask & bit) return false;
            rank_mask |= bit;
        }
        const std::uint64_t expected_ranks =
            members.size() == 64U ? ~std::uint64_t{0} : ((1ULL << members.size()) - 1ULL);
        if (rank_mask != expected_ranks) return false;
    }
    return true;
}

std::uint64_t estimated_kv_bytes(const RouteRequest& request, const ReplicaState& worker) noexcept {
    if (request.kv_bytes_per_token == 0U) return request.kv_bytes_required;
    auto rows = std::max<std::uint64_t>(1U, request.estimated_tokens);
    if (worker.context_tokens != 0U) rows = std::min(rows, worker.context_tokens);
    else if (worker.kv_bytes_total != 0U)
        rows = std::min(rows, std::max<std::uint64_t>(1U, worker.kv_bytes_total / request.kv_bytes_per_token));
    return rows > UINT64_MAX / request.kv_bytes_per_token ? UINT64_MAX : rows * request.kv_bytes_per_token;
}

std::string_view route_reason_name(RouteReason reason) noexcept {
    switch (reason) {
    case RouteReason::session: return "session";
    case RouteReason::prefix: return "prefix";
    case RouteReason::load: return "load";
    case RouteReason::saturated: return "saturated";
    default: return "none";
    }
}

std::string_view work_policy_name(WorkPolicy policy) noexcept {
    return policy == WorkPolicy::priced ? "priced" : policy == WorkPolicy::tokens ? "tokens" : "count";
}

ReplicaRouter::ReplicaRouter(std::size_t replicas, std::size_t affinity_entries, std::size_t block_bytes,
    bool work_aware, bool prefer_capacity)
    : ReplicaRouter(replicas, [&] {
          ReplicaRouterOptions options;
          options.affinity_entries = affinity_entries;
          options.block_bytes = block_bytes;
          options.work = work_aware ? WorkPolicy::tokens : WorkPolicy::count;
          options.prefer_capacity = prefer_capacity;
          options.idle_peer_guard = false;
          options.slot_cap = false;
          return options;
      }()) {}

ReplicaRouter::ReplicaRouter(std::size_t replicas, const ReplicaRouterOptions& options)
    : options_(options), priced_(options.work == WorkPolicy::priced), inflight_(replicas, 0),
      inflight_tokens_(options.work != WorkPolicy::count ? replicas : 0U, 0), reserved_kv_bytes_(replicas, 0),
      ewma_decode_(replicas), ewma_prefill_(replicas),
      sessions_(options.affinity_entries), chains_(options.affinity_entries),
      session_ways_(std::clamp<std::size_t>(options.affinity_entries, 1U, kSessionWays)),
      prefix_ways_(std::clamp<std::size_t>(options.affinity_entries, 1U, kPrefixWays)),
      group_ownership_(replicas), member_leader_(replicas, kNoReplica) {
    if (replicas == 0 || replicas > kMaxReplicas) throw std::invalid_argument("replica router: 1..64 replicas");
    if (options.cluster) {
        validate_cluster_policy(*options.cluster);
        const bool valid_replicas = options.cluster->memory_fit_single_node ? (replicas >= 2U) : (replicas == 1U);
        if (!valid_replicas || !priced_ || !options.slot_cap)
            throw std::invalid_argument("adaptive cluster: require priced work, slot cap and one leader or at least two whole workers");
    }
    if (options.affinity_entries == 0) throw std::invalid_argument("replica router: affinity_entries must be positive");
    if (options.block_bytes == 0) throw std::invalid_argument("replica router: block_bytes must be positive");
    if (options.work != WorkPolicy::count && options.work != WorkPolicy::tokens && options.work != WorkPolicy::priced)
        throw std::invalid_argument("replica router: unknown work policy");
    if (!(options.ewma_alpha > 0.0 && options.ewma_alpha <= 1.0) || !(options.speed_tie >= 0.0) ||
        !std::isfinite(options.speed_tie) || !(options.cohort_dilation >= 0.0) || !std::isfinite(options.cohort_dilation) ||
        !(options.guard_cost_ratio > 0.0) || !std::isfinite(options.guard_cost_ratio) ||
        options.default_generation_tokens == 0)
        throw std::invalid_argument("replica router: invalid policy constants");
}

// Chain hash of block i covers blocks 0..i, so equal hashes mean an equal prefix up to that block boundary.
// Only full blocks count: a partial tail is the part of the prompt most likely to differ.
template<class F> void ReplicaRouter::for_each_block(std::string_view prompt, F&& visit) const {
    std::uint64_t h = kFnvOffset;
    for (std::size_t at = 0; at + options_.block_bytes <= prompt.size(); at += options_.block_bytes) {
        h = fnv(h, prompt.substr(at, options_.block_bytes));
        if (!visit(mix(h))) return;
    }
}

std::uint64_t ReplicaRouter::session_hash(std::string_view session_key) noexcept {
    return mix(fnv(kFnvOffset, session_key));
}

// First slot of the key's set. The table is sets of session_ways_ slots; slots past the last whole set stay unused.
std::size_t ReplicaRouter::session_set(std::uint64_t key) const noexcept {
    return static_cast<std::size_t>(key % (sessions_.size() / session_ways_)) * session_ways_;
}

const ReplicaRouter::Session* ReplicaRouter::find_session(std::uint64_t key) const noexcept {
    const std::size_t first = session_set(key);
    for (std::size_t way = 0; way < session_ways_; ++way) {
        const Session& slot = sessions_[first + way];
        if (slot.key == key && slot.replica_plus_one != 0U) return &slot;
    }
    return nullptr;
}

void ReplicaRouter::bind_session_slot(std::uint64_t key, std::size_t replica) noexcept {
    const std::size_t first = session_set(key);
    Session* target = nullptr;
    for (std::size_t way = 0; way < session_ways_ && !target; ++way)
        if (sessions_[first + way].key == key && sessions_[first + way].replica_plus_one != 0U)
            target = &sessions_[first + way];
    for (std::size_t way = 0; way < session_ways_ && !target; ++way)
        if (sessions_[first + way].replica_plus_one == 0U) target = &sessions_[first + way];
    if (!target) {
        // The set is full: the slot unused for the longest (distance on the wrapping clock) gives way.
        target = &sessions_[first];
        for (std::size_t way = 1; way < session_ways_; ++way) {
            Session& slot = sessions_[first + way];
            if (session_clock_ - slot.used > session_clock_ - target->used) target = &slot;
        }
    }
    *target = Session{key, static_cast<std::uint32_t>(replica + 1U), ++session_clock_};
}

// First slot of the prefix key's set. The table is sets of prefix_ways_ slots; slots past the last whole set stay unused.
std::size_t ReplicaRouter::chain_set(std::uint64_t key) const noexcept {
    return static_cast<std::size_t>(key % (chains_.size() / prefix_ways_)) * prefix_ways_;
}

const ReplicaRouter::Chain* ReplicaRouter::find_chain(std::uint64_t key) const noexcept {
    const std::size_t first = chain_set(key);
    for (std::size_t way = 0; way < prefix_ways_; ++way) {
        const Chain& slot = chains_[first + way];
        if (slot.key == key && slot.mask != 0U) return &slot;
    }
    return nullptr;
}

void ReplicaRouter::record_chain(std::uint64_t key, std::size_t replica) noexcept {
    const std::size_t first = chain_set(key);
    Chain* target = nullptr;
    for (std::size_t way = 0; way < prefix_ways_ && !target; ++way)
        if (chains_[first + way].key == key && chains_[first + way].mask != 0U)
            target = &chains_[first + way];
    for (std::size_t way = 0; way < prefix_ways_ && !target; ++way)
        if (chains_[first + way].mask == 0U) target = &chains_[first + way];
    if (!target) {
        // The set is full: the slot unused for the longest (distance on the wrapping clock) gives way.
        target = &chains_[first];
        for (std::size_t way = 1; way < prefix_ways_; ++way) {
            Chain& slot = chains_[first + way];
            if (chain_clock_ - slot.used > chain_clock_ - target->used) target = &slot;
        }
        *target = Chain{key, 0U, 0U};
    } else if (target->key != key) {
        *target = Chain{key, 0U, 0U};
    }
    target->mask |= 1ULL << replica;
    target->used = ++chain_clock_;
}

void ReplicaRouter::clear_chain(std::uint64_t key, std::size_t replica) noexcept {
    const std::size_t first = chain_set(key);
    for (std::size_t way = 0; way < prefix_ways_; ++way) {
        Chain& slot = chains_[first + way];
        if (slot.key != key || slot.mask == 0U) continue;
        slot.mask &= ~(1ULL << replica);
        if (!slot.mask) slot = Chain{};
        return;
    }
}

void ReplicaRouter::observe_ownership(std::size_t leader, bool joint, std::uint64_t epoch) noexcept {
    if (leader >= group_ownership_.size()) return;
    auto& state = group_ownership_[leader];
    if (state.confirmed_epoch && epoch <= *state.confirmed_epoch) return;
    state.confirmed_epoch = epoch;
    state.joint = joint;
    if (!joint) state.split_at = std::chrono::steady_clock::now();
}

void ReplicaRouter::confirm_ownership(std::size_t leader, bool joint, std::uint64_t epoch) noexcept {
    const std::lock_guard lock(mutex_);
    if (options_.cluster && leader < inflight_.size()) observe_ownership(leader, joint, epoch);
}

std::size_t ReplicaRouter::place(const RouteRequest& request, std::span<const ReplicaState> states) {
    return place(request, states, 0);
}

std::size_t ReplicaRouter::place(const RouteRequest& request, std::span<const ReplicaState> states,
    std::uint64_t excluded, AdmissionDrain* drain) {
    if (states.size() != inflight_.size()) throw std::invalid_argument("replica router: one state per replica");
    if (drain) drain->requested = 0;
    const std::lock_guard lock(mutex_);
    const std::size_t n = inflight_.size();
    const auto* policy = options_.cluster ? &*options_.cluster : nullptr;
    const auto candidate = [&](std::size_t r) {
        return states[r].healthy && !((excluded >> r) & 1U) &&
            (!policy || (!states[r].worker_instance_id.empty() &&
                         (options_.allow_heterogeneous ? !states[r].execution_identity.empty()
                                                       : states[r].execution_identity == policy->execution_identity)));
    };
    // Track lockstep/TP group consistency across all disjoint groups (supports pairs, cliques, and multi-group topologies).
    struct GroupInfo {
        std::string_view name;
        std::uint64_t mask = 0;
        std::size_t leader = kNoReplica;
        bool consistent = false;
        bool all_candidates = false;
    };
    std::vector<GroupInfo> groups;
    std::array<int, kMaxReplicas> worker_group{};
    worker_group.fill(-1);
    std::uint64_t inconsistent_group_mask = 0;
    std::uint64_t broken_group_mask = 0;
    std::uint64_t joint_multilane_group_mask = 0;
    const std::uint64_t all_workers_mask = n == kMaxReplicas ? ~std::uint64_t{0} : ((1ULL << n) - 1ULL);
    if (policy && n >= 2U && cluster_members_compatible(*policy, states)) {
        for (std::size_t r = 0; r < n; ++r) {
            if (states[r].cluster.group.empty()) {
                member_leader_[r] = kNoReplica;
                continue;
            }
            if (worker_group[r] != -1) continue;
            const int gidx = static_cast<int>(groups.size());
            GroupInfo info;
            info.name = states[r].cluster.group;
            info.consistent = true;
            bool all_candidates = true;
            std::optional<std::uint64_t> epoch;
            bool all_joint = false;
            bool first_member = true;
            for (std::size_t j = r; j < n; ++j) {
                if (states[j].cluster.group != info.name) continue;
                worker_group[j] = gidx;
                info.mask |= 1ULL << j;
                all_candidates &= candidate(j);
                if (states[j].cluster.rank == 0) info.leader = j;
                if (!states[j].ownership_epoch) {
                    info.consistent = false;
                } else if (first_member) {
                    epoch = states[j].ownership_epoch;
                    all_joint = states[j].joint;
                    first_member = false;
                } else if (states[j].ownership_epoch != epoch || states[j].joint != all_joint) {
                    info.consistent = false;
                }
            }
            if (info.leader == kNoReplica) info.consistent = false;
            info.all_candidates = all_candidates && info.leader != kNoReplica;
            for (std::size_t j = r; j < n; ++j) {
                if (worker_group[j] == gidx) member_leader_[j] = info.leader;
            }
            if (!info.all_candidates) broken_group_mask |= info.mask;
            if (info.consistent && info.all_candidates) observe_ownership(info.leader, all_joint, *epoch);
            else if (!info.consistent) inconsistent_group_mask |= info.mask;
            if (info.leader < group_ownership_.size() && group_ownership_[info.leader].joint &&
                inflight_[info.leader] > 1) {
                joint_multilane_group_mask |= info.mask;
            }
            groups.push_back(info);
        }
    }
    const bool whole_cluster_group = groups.size() == 1U && groups.front().mask == all_workers_mask;
    const auto shadow = [&](std::size_t r) {
        const int gidx = worker_group[r];
        return gidx >= 0 && groups[static_cast<std::size_t>(gidx)].consistent &&
            states[r].joint && states[r].cluster.rank > 0 &&
            states[r].ownership_epoch && states[r].capacity.shadow_epoch == *states[r].ownership_epoch;
    };
    const auto load = [&](std::size_t r) -> std::uint64_t {
        auto reported = reported_load(states[r]);
        if (shadow(r) && reported != UINT64_MAX)
            reported -= std::min(states[r].capacity.shadow_slots, states[r].capacity.slots_busy);
        if (!states[r].routed_at_probe) return std::max(reported, inflight_[r]);
        if (reported == ~0ULL) return reported;
        // Untracked work (placed outside this router) as of the probe, plus the router's live count.
        const std::uint64_t untracked = reported - std::min(reported, *states[r].routed_at_probe);
        const std::uint64_t own = inflight_[r];
        return untracked > ~std::uint64_t{0} - own ? ~std::uint64_t{0} : own + untracked;
    };
    const auto local_capable = [&](std::size_t r) -> bool {
        if (!policy || policy->curve.worker_local_ms.empty()) return true;
        if (r >= policy->curve.worker_local_ms.size()) return false;
        const auto& wc = policy->curve.worker_local_ms[r];
        return !wc.empty() && std::isfinite(wc.front()) && wc.front() > 0.0;
    };
    // A request that holds no slot (a control request) is outside the cap, the KV credit and every ledger.
    const bool holds = request.holds_slot;
    const auto slot_free = [&](std::size_t r) {
        if (!options_.slot_cap || !holds) return true;
        return !(drain && (drain->reserved & (1ULL << r))) && load(r) < states[r].capacity.slots_total;
    };
    const auto reserved_kv_outstanding = [&](std::size_t r) -> std::uint64_t {
        const auto total = reserved_kv_bytes_[r];
        if (!states[r].reserved_kv_at_probe || !states[r].routed_at_probe ||
            states[r].capacity.slots_busy < *states[r].routed_at_probe)
            return total;
        return total - std::min(total, *states[r].reserved_kv_at_probe);
    };
    const auto kv_fits = [&](std::size_t r, bool without_own_reservations) {
        const auto required = estimated_kv_bytes(request, states[r]);
        if (required == 0U || !holds) return true;
        const auto free = states[r].capacity.kv_bytes_free.value_or(0U);
        const auto held = without_own_reservations ? 0U : std::min(free, reserved_kv_outstanding(r));
        return required <= free - held;
    };
    const auto slot_and_kv_ready = [&](std::size_t r) {
        return candidate(r) && slot_free(r) && kv_fits(r, false);
    };
    const auto usable = [&](std::size_t r) {
        if (!slot_and_kv_ready(r)) return false;
        if (holds && policy) {
            if (!local_capable(r)) return false;
            if (!whole_cluster_group &&
                (((inconsistent_group_mask | broken_group_mask | joint_multilane_group_mask) >> r) & 1U))
                return false;
        }
        return true;
    };
    // Healthy, local-capable, and only work or a transient group transition stands in the way.
    const auto waits_for_capacity = [&](std::size_t r) {
        if (!options_.slot_cap || !holds || !candidate(r) || !local_capable(r) || usable(r) || !kv_fits(r, true))
            return false;
        if (policy && !whole_cluster_group && ((broken_group_mask >> r) & 1U)) return false;
        return true;
    };
    const auto refused = [&](bool saturated) {
        last_reason_ = saturated ? RouteReason::saturated : RouteReason::none;
        return kNoReplica;
    };
    const bool work_aware = !inflight_tokens_.empty();
    const auto incoming = estimated_work(request);
    const auto work = [&](std::size_t r) {
        // A status poll may see jobs submitted outside this router. Price those untracked jobs
        // at the arriving request's size, and avoid counting local reservations twice.
        const auto untracked = load(r) - inflight_[r];
        return static_cast<double>(inflight_tokens_[r]) + static_cast<double>(untracked) * static_cast<double>(incoming);
    };

    // Millisecond objective of the priced policy. An estimate that has gone without a sample while its replica was
    // passed over moves toward the fastest known one (confidence()), so a single bad sample cannot keep a replica
    // out of rotation. Unknown speeds take the mean of the known ones (so an unmeasured replica is neither favoured
    // nor avoided); with none known both phases weigh one unit per token, which is the token-sum rule. Speeds within
    // speed_tie of the fastest count as the fastest, so two like nodes tie exactly and the tie-break (requests in
    // flight, KV bucket, round robin) decides instead of estimator noise.
    const double prompt = static_cast<double>(prefill_work(request));
    const double output = static_cast<double>(generation_work(request, options_.default_generation_tokens));
    std::array<double, kMaxReplicas> prefill_cost{}, decode_cost{};
    if (priced_) {
        const auto resolve = [&](std::array<double, kMaxReplicas>& cost, const std::vector<Estimate>& own,
                                 double ReplicaState::* supplied, double prior) {
            double fastest = 0.0;
            for (std::size_t r = 0; r < n; ++r) {
                cost[r] = own[r].value > 0.0 ? own[r].value : states[r].*supplied > 0.0 ? states[r].*supplied : 0.0;
                if (candidate(r) && cost[r] > 0.0) fastest = fastest > 0.0 ? std::min(fastest, cost[r]) : cost[r];
            }
            double sum = 0.0;
            std::size_t known = 0;
            for (std::size_t r = 0; r < n; ++r) {
                if (!(cost[r] > 0.0)) continue;
                if (fastest > 0.0 && cost[r] > fastest && own[r].value > 0.0)
                    cost[r] = fastest + confidence(own[r]) * (cost[r] - fastest);
                if (!candidate(r)) continue;
                sum += cost[r];
                ++known;
            }
            const double neutral = known ? sum / static_cast<double>(known) : prior;
            if (!known) fastest = prior;
            for (std::size_t r = 0; r < n; ++r) {
                if (!(cost[r] > 0.0)) cost[r] = neutral;
                if (cost[r] <= fastest * (1.0 + options_.speed_tie)) cost[r] = fastest;
            }
        };
        resolve(prefill_cost, ewma_prefill_, &ReplicaState::ewma_prefill_ms_per_ktok,
                policy ? policy->prefill_ms_per_ktok : 1000.0);
        resolve(decode_cost, ewma_decode_, &ReplicaState::ewma_ms_per_token, policy ? policy->curve.local_ms.front() : 1.0);
        if (policy && !policy->curve.worker_local_ms.empty()) {
            for (std::size_t r = 0; r < n; ++r) {
                if (ewma_decode_[r].value > 0.0 || states[r].ewma_ms_per_token > 0.0) continue;
                if (r < policy->curve.worker_local_ms.size() && !policy->curve.worker_local_ms[r].empty() &&
                    policy->curve.worker_local_ms[r].front() > 0.0) {
                    decode_cost[r] = policy->curve.worker_local_ms[r].front();
                }
            }
        }
    }
    const auto own_cost = [&](std::size_t r) {   // the request alone on an idle replica, nothing cached
        return prompt * prefill_cost[r] / 1000.0 + output * decode_cost[r];
    };
    const auto admission = [&](std::size_t r, double prefix_fraction) {
        const auto slots = load(r);
        const double untracked = static_cast<double>(slots - std::min(slots, inflight_[r]));
        const double prefilling = static_cast<double>(inflight_tokens_[r]) + untracked * prompt;
        if (policy) {
            auto price = cluster_admission_cost(*policy, {slots, prefilling, prefill_work(request), prompt * prefix_fraction,
                                                         output, prefill_cost[r], decode_cost[r], r});
            // Count the prompt delay exposed to unprotected incumbent lanes.
            const bool mixed = request.co_forward_eligible && prefix_fraction <= 0 && request.session_key.empty() &&
                co_forward_tier(policy->tier) && prefill_work(request) <= states[r].phase_prompt_rows;
            if (holds && slots && price.uncached_tokens >= policy->long_prefill_tokens && !mixed) {
                if (policy->memory_fit_single_node && policy->defer_unprotected_prefill)
                    price.ms = std::numeric_limits<double>::infinity();
                price.ms += static_cast<double>(slots) * price.uncached_tokens * prefill_cost[r] / 1000;
            }
            return price;
        }
        return ClusterCost{(prefilling + (1.0 - prefix_fraction) * prompt) * prefill_cost[r] / 1000.0 +
               (1.0 + options_.cohort_dilation * static_cast<double>(slots)) * output * decode_cost[r]};
    };
    const auto cost = [&](std::size_t r, double fraction) { return admission(r, fraction).ms; };
    const auto idle = [&](std::size_t r) {
        return load(r) == 0U && (inflight_tokens_.empty() || inflight_tokens_[r] == 0U);
    };
    const auto free_kv = [&](std::size_t i) -> std::optional<std::uint64_t> {
        // Compare KV only when both workers publish a credit. A legacy/unknown value is not a zero.
        const auto kv = states[i].capacity.kv_bytes_free;
        if (!kv) return {};
        return *kv - std::min(*kv, reserved_kv_outstanding(i));
    };
    const auto less_loaded = [&](std::size_t a, std::size_t b) {
        if (work_aware) {
            const double aw = work(a), bw = work(b);
            if (aw != bw) return aw < bw;
        }
        return load(a) < load(b);
    };

    // Least loaded usable replica: the fallback, and the reference of the imbalance rule.
    std::size_t least = kNoReplica;
    bool saturated = false;
    if (priced_) {
        std::uint64_t tied = 0;
        double lowest = 0.0;
        for (std::size_t r = 0; r < n; ++r) {
            saturated |= waits_for_capacity(r);
            if (!usable(r)) continue;
            const double j = cost(r, 0.0);
            if (!tied || j < lowest) { lowest = j; tied = 1ULL << r; }
            else if (j == lowest) tied |= 1ULL << r;
        }
        if (tied & (tied - 1U)) {
            // Equal cost: the replica with fewer requests in flight. With cohort_dilation = 0 this is what keeps
            // decoding requests spread without a price for the cohort.
            std::uint64_t fewest = ~std::uint64_t{0}, kept = 0;
            for (std::size_t r = 0; r < n; ++r) {
                if (!((tied >> r) & 1U)) continue;
                const auto slots = load(r);
                if (slots < fewest) { fewest = slots; kept = 1ULL << r; }
                else if (slots == fewest) kept |= 1ULL << r;
            }
            tied = kept;
        }
        if (policy && (tied & (tied - 1U))) {
            // Equal cost and load: prefer replicas not belonging to an active joint group so active lockstep
            // cohorts are not split while genuinely idle independent replicas exist.
            std::uint64_t non_active_joint = 0;
            for (std::size_t r = 0; r < n; ++r) {
                if (!((tied >> r) & 1U)) continue;
                const int gidx = worker_group[r];
                const std::size_t g_leader = gidx >= 0 ? groups[static_cast<std::size_t>(gidx)].leader : kNoReplica;
                if (!(g_leader < group_ownership_.size() && group_ownership_[g_leader].joint && inflight_[g_leader] > 0))
                    non_active_joint |= 1ULL << r;
            }
            if (non_active_joint) tied = non_active_joint;
        }
        if (options_.prefer_capacity && (tied & (tied - 1U))) {
            // 5 % buckets of free KV against the largest published total (or free amount) of the tied replicas: a
            // few bytes of difference between two status reads no longer decide a whole burst.
            std::uint64_t reference = 0;
            bool all_publish = true;
            for (std::size_t r = 0; r < n; ++r) {
                if (!((tied >> r) & 1U)) continue;
                const auto kv = states[r].capacity.kv_bytes_free;
                all_publish &= kv.has_value();
                reference = std::max({reference, states[r].kv_bytes_total, kv.value_or(0U)});
            }
            const auto keep_best = [&](auto&& rank) {
                std::uint64_t best = 0, kept = 0;
                for (std::size_t r = 0; r < n; ++r) {
                    if (!((tied >> r) & 1U)) continue;
                    const std::uint64_t value = rank(r);
                    if (!kept || value > best) { best = value; kept = 1ULL << r; }
                    else if (value == best) kept |= 1ULL << r;
                }
                tied = kept;
            };
            if (all_publish && reference != 0U)
                keep_best([&](std::size_t r) {
                    return static_cast<std::uint64_t>(20.0 * static_cast<double>(*free_kv(r)) / static_cast<double>(reference));
                });
            keep_best([&](std::size_t r) { return states[r].capacity.slots_total; });
        }
        for (std::size_t step = 0; tied && step < n; ++step) {
            const std::size_t r = (cursor_ + step) % n;
            if ((tied >> r) & 1U) { least = r; break; }
        }
    } else {
        for (std::size_t r = 0; r < n; ++r) {
            saturated |= waits_for_capacity(r);
            if (!usable(r)) continue;
            if (least == kNoReplica) { least = r; continue; }
            if (less_loaded(r, least)) { least = r; continue; }
            if (less_loaded(least, r)) continue;
            if (options_.prefer_capacity) {
                const auto a = free_kv(r), b = free_kv(least);
                if (a && b && *a != *b) {
                    if (*a > *b) least = r;
                    continue;
                }
                if (states[r].capacity.slots_total != states[least].capacity.slots_total) {
                    if (states[r].capacity.slots_total > states[least].capacity.slots_total) least = r;
                    continue;
                }
            }
            const double ea = states[r].ewma_ms_per_token, eb = states[least].ewma_ms_per_token;
            if (ea > 0 && eb > 0 && ea < eb) least = r;
        }
    }
    std::size_t joint_fallback = kNoReplica;
    if (least == kNoReplica && holds && policy && !whole_cluster_group && joint_multilane_group_mask != 0) {
        for (const auto& g : groups) {
            if (!g.consistent || !g.all_candidates || g.leader == kNoReplica) continue;
            if (!((joint_multilane_group_mask >> g.leader) & 1U)) continue;
            if (!slot_and_kv_ready(g.leader) || !local_capable(g.leader)) continue;
            joint_fallback = g.leader;
            break;
        }
    }
    if (least == kNoReplica && joint_fallback == kNoReplica) return refused(saturated);

    std::size_t chosen = kNoReplica;
    RouteReason reason = RouteReason::load;
    std::uint64_t session_key = 0;
    if (!request.session_key.empty()) {
        session_key = session_hash(request.session_key);
        if (const Session* session = find_session(session_key)) {
            const std::size_t holder = session->replica_plus_one - 1U;
            if (holder < n && states[holder].healthy && !((excluded >> holder) & 1U)) {
                const int holder_gidx = worker_group[holder];
                const bool in_joint_multilane = holds && policy && !whole_cluster_group &&
                    ((joint_multilane_group_mask >> holder) & 1U);
                const bool joint_leader_widening = in_joint_multilane && holder_gidx >= 0 &&
                    !(((inconsistent_group_mask | broken_group_mask) >> holder) & 1U) &&
                    groups[static_cast<std::size_t>(holder_gidx)].consistent &&
                    groups[static_cast<std::size_t>(holder_gidx)].all_candidates &&
                    groups[static_cast<std::size_t>(holder_gidx)].leader == holder &&
                    slot_and_kv_ready(holder) && local_capable(holder);
                if (!usable(holder) && !joint_leader_widening) {
                    // Only escape when opted in, holder is at slot capacity, the request carries its full prompt
                    // (not worker-only session state), and another usable replica is genuinely idle.
                    const bool full_holder = options_.slot_cap && holds && !slot_free(holder);
                    bool has_idle_peer = false;
                    if (options_.session_escape_when_full && full_holder && request.full_prompt &&
                        !request.prompt_bytes.empty()) {
                        for (std::size_t r = 0; r < n; ++r) {
                            if (r != holder && usable(r) && idle(r)) { has_idle_peer = true; break; }
                        }
                    }
                    if (!has_idle_peer) {
                        const bool waits = waits_for_capacity(holder);
                        if (waits && drain && in_joint_multilane) {
                            const std::size_t g_leader = holder_gidx >= 0
                                ? groups[static_cast<std::size_t>(holder_gidx)].leader : kNoReplica;
                            if (g_leader != kNoReplica) drain->requested = 1ULL << g_leader;
                        }
                        return refused(waits);
                    }
                } else {
                    chosen = holder;
                    reason = RouteReason::session;
                }
            }
        }
    }
    double chosen_fraction = 0;
    if (chosen == kNoReplica) {
        // Per replica: the depth of the deepest block recorded for it. The key of a block is the hash of the whole
        // prefix up to it, so a recorded block proves every block before it: a slot that another prompt evicted in
        // between is passed over and the scan goes on to the deeper blocks.
        std::uint64_t usable_mask = 0;
        for (std::size_t r = 0; r < n; ++r) if (usable(r)) usable_mask |= 1ULL << r;
        std::array<std::size_t, kMaxReplicas> blocks{};
        std::uint64_t best_mask = 0;
        std::size_t depth = 0, at = 0;
        for_each_block(request.prompt_bytes, [&](std::uint64_t key) {
            ++at;
            const Chain* c = find_chain(key);
            const std::uint64_t holders = c ? c->mask & usable_mask : 0U;
            if (!holders) return true;
            best_mask = holders; depth = at;
            for (std::size_t r = 0; r < n; ++r) if ((holders >> r) & 1U) blocks[r] = at;
            return true;
        });
        if (depth != 0) {
            const auto fraction = [&](std::size_t r) {
                return std::min(1.0, static_cast<double>(blocks[r]) * static_cast<double>(options_.block_bytes) /
                                         static_cast<double>(request.prompt_bytes.size()));
            };
            const auto priced = [&](std::size_t r) { return cost(r, fraction(r)); };
            // The request's own decode with no cohort: paid wherever the request runs.
            const auto own_decode = [&](std::size_t r) { return output * decode_cost[r]; };
            std::size_t best = kNoReplica;
            for (std::size_t r = 0; r < n; ++r) {
                if (!((best_mask >> r) & 1U)) continue;
                if (best == kNoReplica || (priced_ ? priced(r) < priced(best) : less_loaded(r, best))) best = r;
            }
            // A hot prefix may not pile a whole burst on one node: more than one request of imbalance overrides affinity.
            bool keep = policy ? priced(best) < priced(least) || best == least
                      : priced_ ? priced(best) <= priced(least) + own_cost(best)
                      : work_aware ? work(best) - work(least) <= static_cast<double>(incoming)
                                   : load(best) - load(least) <= 1U;
            // Nor may it leave a whole node idle: a busy holder keeps the request only for a long prefix that still
            // makes it clearly cheaper than the idle node.
            if (keep && options_.idle_peer_guard && !idle(best)) {
                std::size_t peer = kNoReplica;
                for (std::size_t r = 0; r < n; ++r) {
                    if (r == best || !usable(r) || !idle(r)) continue;
                    if (peer == kNoReplica || (priced_ && priced(r) < priced(peer))) peer = r;
                }
                if (peer != kNoReplica) {
                    const double matched = static_cast<double>(prefill_work(request)) * fraction(best);
                    const std::uint64_t block_tokens = std::max<std::uint64_t>(options_.block_bytes / 4U, 1U);
                    const std::uint64_t minimum =
                        options_.guard_min_prefix_tokens != ReplicaRouterOptions::kGuardPrefixAuto
                            ? options_.guard_min_prefix_tokens
                            : priced_ ? block_tokens : ReplicaRouterOptions::kGuardCountingBlocks * block_tokens;
                    keep = matched >= static_cast<double>(minimum);
                    if (keep && priced_) {
                        // Only what differs between the two replicas is compared. The decode both would pay is the
                        // same milliseconds on either side and pulls the ratio toward 1: with it, a large output
                        // limit alone moved a conversation off its cached prompt.
                        const auto worker_decode_1 = [&](std::size_t r) {
                            if (policy && r < policy->curve.worker_local_ms.size() &&
                                !policy->curve.worker_local_ms[r].empty() &&
                                policy->curve.worker_local_ms[r].front() > 0.0)
                                return policy->curve.worker_local_ms[r].front();
                            return policy ? policy->curve.local_ms.front() : decode_cost[r];
                        };
                        const double common = policy ? output * std::min(worker_decode_1(best), worker_decode_1(peer))
                                                     : std::min(own_decode(best), own_decode(peer));
                        keep = priced(best) - common < options_.guard_cost_ratio * (priced(peer) - common);
                    }
                }
            }
            if (keep) { chosen = best; reason = RouteReason::prefix; }
            chosen_fraction = fraction(keep ? best : least);
        }
    } else if (holds && policy && request.full_prompt && !request.prompt_bytes.empty()) {
        std::size_t depth = 0, at = 0;
        for_each_block(request.prompt_bytes, [&](std::uint64_t key) {
            ++at;
            const Chain* c = find_chain(key);
            if (c && ((c->mask >> chosen) & 1U)) depth = at;
            return true;
        });
        if (depth != 0)
            chosen_fraction = std::min(1.0, static_cast<double>(depth) * static_cast<double>(options_.block_bytes) /
                                                static_cast<double>(request.prompt_bytes.size()));
    }
    if (chosen == kNoReplica) {
        if (least != kNoReplica) {
            chosen = least;
            if (priced_) cursor_ = (chosen + 1U) % n;
        } else {
            chosen = joint_fallback;
        }
    }

    if (holds && policy) {
        using Mode = ClusterExecutionMode;
        const auto price = admission(chosen, chosen_fraction);
        if (!std::isfinite(price.ms)) {
            if (drain) drain->requested = 1ULL << chosen;
            ++cluster_.prefill_deferrals;
            return refused(true);
        }
        ClusterDemand demand;
        demand.requests = 1;
        demand.prompt_tokens = prompt;
        demand.local_prefill_ms_per_ktok = prefill_cost[chosen];
        demand.prefix_saved_ms = price.prefix_saved_ms;
        demand.output_tokens = output;
        demand.local_limits.assign(n, 0);
        demand.worker_prefill_ms_per_ktok.assign(n, 0.0);
        demand.worker_inflight.assign(n, 0);
        for (std::size_t r = 0; r < n; ++r) {
            demand.worker_prefill_ms_per_ktok[r] = prefill_cost[r];
            demand.worker_inflight[r] = load(r);
            if (!candidate(r) || (!whole_cluster_group && ((broken_group_mask >> r) & 1U))) continue;
            demand.requests += std::min(load(r), ~std::uint64_t{0} - demand.requests);
            demand.prefill_pressure |= inflight_tokens_[r] >= policy->long_prefill_tokens;
            demand.active_workers_mask |= 1ULL << r;
            demand.local_limits[r] = states[r].capacity.slots_total;
            const auto need = estimated_kv_bytes(request, states[r]);
            if (need) {
                const auto free = free_kv(r).value_or(0);
                const auto retired = shadow(r) ? states[r].capacity.shadow_kv_bytes : 0;
                const auto available = free + std::min(UINT64_MAX - free, retired);
                const auto lanes = load(r);
                demand.local_limits[r] = std::min(demand.local_limits[r],
                    lanes + std::min(UINT64_MAX - lanes, available / need));
            }
            if (load(r) > 0) demand.decode_busy_mask |= 1ULL << r;
            if (usable(r) && idle(r)) demand.prefill_capable_mask |= 1ULL << r;
        }
        demand.prefill_pressure |= price.uncached_tokens >= policy->long_prefill_tokens;
        if (!cluster_members_compatible(*policy, states)) return refused(false);
        if (whole_cluster_group) {
            if (!groups.front().all_candidates) return refused(false);
            if (!groups.front().consistent) return refused(true); // sweep straddled a transition
        }
        ClusterDecision decision;
        bool has_decision = false;
        std::size_t lockstep_leader = kNoReplica;
        bool has_lockstep = false;
        std::uint64_t decision_active_mask = 0;
        const auto local_step_ms = [&](std::size_t r, std::uint64_t w) -> double {
            if (w == 0U) return 0.0;
            const std::vector<double>* curve = &policy->curve.local_ms;
            if (!policy->curve.worker_local_ms.empty()) {
                if (r >= policy->curve.worker_local_ms.size()) return 0.0;
                curve = &policy->curve.worker_local_ms[r];
            }
            return w <= curve->size() ? (*curve)[static_cast<std::size_t>(w - 1U)] : 0.0;
        };
        for (std::size_t gidx = 0; gidx < groups.size(); ++gidx) {
            const auto& g = groups[gidx];
            if (!g.all_candidates || !g.consistent) continue;
            const std::size_t leader = g.leader;
            const auto& own = group_ownership_[leader];
            ClusterDemand group_demand = demand;
            group_demand.active_workers_mask = demand.active_workers_mask & g.mask;
            std::uint64_t group_load = 0;
            bool group_prefill_pressure = price.uncached_tokens >= policy->long_prefill_tokens;
            for (std::size_t r = 0; r < n; ++r) {
                if (!((g.mask >> r) & 1U)) continue;
                group_load += std::min(load(r), ~std::uint64_t{0} - group_load);
                group_prefill_pressure |= inflight_tokens_[r] >= policy->long_prefill_tokens;
            }
            group_demand.requests = 1U + std::min(group_load, ~std::uint64_t{0} - 1U);
            group_demand.prefill_pressure = group_prefill_pressure;
            group_demand.pair_active = own.joint && inflight_[leader] > 0;
            if (drain && drain->batch_size > 1 && !request.local_only && !group_demand.prefill_pressure &&
                request.session_key.empty() && !request.media_parts && price.prefix_saved_ms <= 0)
                group_demand.batch_size = drain->batch_size;
            // Account for joint lanes on shadows without counting them a
            // second time in C. At split the old shadow may be retired in place.
            const auto fits_batch = [&](std::size_t r) {
                const auto need = estimated_kv_bytes(request, states[r]);
                if (!need) return true;
                const auto free = free_kv(r).value_or(0);
                auto outstanding = r == leader ? 0U : reserved_kv_bytes_[leader];
                if (shadow(r) && own.confirmed_epoch == states[r].ownership_epoch)
                    outstanding -= std::min(outstanding, states[r].capacity.shadow_kv_bytes);
                return outstanding <= free && need <= (free - outstanding) / group_demand.batch_size;
            };
            bool peers_idle = true;
            bool peers_zero_load = true;
            bool group_usable = slot_and_kv_ready(leader) && fits_batch(leader);
            bool group_exact = states[leader].cluster.exact;
            bool group_can_split = states[leader].cluster.can_split;
            std::uint64_t min_group_slots = std::min(std::uint64_t{states[leader].cluster.lockstep_slots},
                                                     states[leader].capacity.slots_total);
            for (std::size_t r = 0; r < n; ++r) {
                if (r == leader || !((g.mask >> r) & 1U)) continue;
                peers_idle &= idle(r);
                peers_zero_load &= load(r) == 0U;
                group_usable &= slot_and_kv_ready(r) && fits_batch(r);
                group_exact &= states[r].cluster.exact;
                group_can_split &= states[r].cluster.can_split;
                min_group_slots = std::min({min_group_slots, std::uint64_t{states[r].cluster.lockstep_slots},
                                            states[r].capacity.slots_total});
            }
            const bool owned = group_demand.requests == 1 ||
                (group_demand.pair_active && peers_zero_load && load(leader) == inflight_[leader]);
            const bool rejoining = group_demand.requests == 1 && !own.joint;
            const bool dwell = std::chrono::steady_clock::now() - own.split_at >=
                std::chrono::milliseconds(policy->rejoin_dwell_ms);
            const bool rejoin_ok = !rejoining || cluster_rejoin_worthwhile(*policy,
                {generation_work(request, options_.default_generation_tokens), price.prefix_saved_ms, peers_idle, dwell,
                 g.mask});
            const bool pair_eligible = !request.local_only && owned && group_usable &&
                group_demand.priced_width() <= min_group_slots &&
                (reason != RouteReason::session || chosen == leader);
            group_demand.lockstep_capable = pair_eligible && rejoin_ok;
            group_demand.lockstep_eligible_mask = group_demand.lockstep_capable ? g.mask : 0U;
            group_demand.ring_prefill_capable = pair_eligible && (!rejoining || (peers_idle && dwell));
            group_demand.lockstep_exact = group_exact;
            group_demand.can_split = group_can_split;

            auto cand = choose_cluster_mode(*policy, group_demand);
            bool allow_lockstep = cand.mode == Mode::lockstep_pair && cand.tp_mask == g.mask;
            if (allow_lockstep && least != kNoReplica && worker_group[chosen] != static_cast<int>(gidx)) {
                const auto cur = load(chosen);
                const double chosen_ms = cur < ~std::uint64_t{0} ? local_step_ms(chosen, cur + 1U) : 0.0;
                if (chosen_ms > 0.0 && chosen_ms <= cand.pair_ms) allow_lockstep = false;
            }
            if (allow_lockstep) {
                const bool better = !has_lockstep || cand.pair_ms < decision.pair_ms ||
                    (cand.pair_ms == decision.pair_ms &&
                     (cand.tp_size < decision.tp_size ||
                      (cand.tp_size == decision.tp_size && cand.tp_mask < decision.tp_mask)));
                if (better) {
                    decision = cand;
                    lockstep_leader = leader;
                    has_lockstep = true;
                    has_decision = true;
                }
            } else if (!has_lockstep && cand.mode != Mode::lockstep_pair) {
                const bool is_chosen_group = worker_group[chosen] == static_cast<int>(gidx);
                if (!has_decision || (cand.prefill_ring && !decision.prefill_ring) ||
                    (is_chosen_group && !decision.prefill_ring)) {
                    decision = cand;
                    decision_active_mask = group_demand.active_workers_mask;
                    has_decision = true;
                }
            }
        }
        if (!has_decision || (!has_lockstep && !decision.prefill_ring &&
            (decision.requests != demand.requests || decision_active_mask != demand.active_workers_mask)))
            decision = choose_cluster_mode(*policy, demand);
        if (request.local_only) decision.reason = "joint_admission_declined";
        if (decision.mode == Mode::lockstep_pair && has_lockstep && lockstep_leader != kNoReplica) {
            chosen = lockstep_leader;
            if (reason == RouteReason::prefix) reason = RouteReason::load;
        } else {
            // No live multi-lane reshuffle within a group currently executing a multi-lane joint cohort.
            // Wait for a legal boundary, then place the newcomer on the released peer whenever possible.
            const int chosen_gidx = worker_group[chosen];
            if (chosen_gidx >= 0) {
                const std::size_t g_leader = groups[static_cast<std::size_t>(chosen_gidx)].leader;
                if (g_leader < group_ownership_.size() && group_ownership_[g_leader].joint &&
                    inflight_[g_leader] > 1) {
                    if (drain) drain->requested = 1ULL << g_leader;
                    return refused(true);
                }
            }
        }
        decision.requests = demand.requests;
        decision.selected = chosen;
        decision.marginal_ms = price.ms;
        decision.uncached_tokens = price.uncached_tokens;
        cluster_.record(decision);
    }
    if (holds) {
        ++inflight_[chosen];
        reserved_kv_bytes_[chosen] += estimated_kv_bytes(request, states[chosen]);
        if (work_aware) inflight_tokens_[chosen] += priced_ ? prefill_work(request) : incoming;
        // The estimates of an idle replica that this placement passed over grow one step older.
        if (priced_ && options_.estimator_stale_placements != 0U)
            for (std::size_t r = 0; r < n; ++r) {
                if (r == chosen || !candidate(r) || inflight_[r] != 0U) continue;
                for (auto* estimate : {&ewma_decode_[r], &ewma_prefill_[r]})
                    if (estimate->passed_over < options_.estimator_stale_placements) ++estimate->passed_over;
            }
    }
    // Only a generation leaves state on the worker: it binds its session and records its prompt. A control request
    // (a session command, a tokenize call) follows the binding and the prefix it finds and writes neither, so a
    // command for an unknown session, or one that had to go to another replica, cannot move a session's binding.
    if (holds) {
        if (session_key != 0U) bind_session_slot(session_key, chosen);
        for_each_block(request.prompt_bytes, [&](std::uint64_t key) {
            record_chain(key, chosen);
            return true;
        });
    }
    last_reason_ = reason;
    return chosen;
}

double ReplicaRouter::confidence(const Estimate& estimate) const noexcept {
    if (options_.estimator_stale_placements == 0U) return 1.0;
    return 1.0 - std::min(1.0, static_cast<double>(estimate.passed_over) /
                                   static_cast<double>(options_.estimator_stale_placements));
}

void ReplicaRouter::sample(Estimate& estimate, double value) const noexcept {
    if (!std::isfinite(value) || !(value > 0.0)) return;
    if (estimate.offered < options_.estimator_warmup_samples) { ++estimate.offered; return; }
    // An aged estimate weighs less against its next sample by the fraction it aged: a fully stale one is replaced.
    const double alpha = std::max(options_.ewma_alpha, 1.0 - confidence(estimate));
    estimate.value = estimate.value > 0.0 ? estimate.value + alpha * (value - estimate.value) : value;
    estimate.passed_over = 0;
}

void ReplicaRouter::first_token(std::size_t replica, const RouteRequest& request, double ttft_ms) noexcept {
    const std::lock_guard lock(mutex_);
    if (!request.holds_slot || replica >= inflight_.size() || inflight_[replica] == 0) return;
    const auto prompt = prefill_work(request);
    if (priced_) {
        auto& tokens = inflight_tokens_[replica];
        tokens -= std::min(tokens, prompt);
    }
    sample(ewma_prefill_[replica], ttft_ms / std::max(0.25, static_cast<double>(prompt) / 1000.0));
}

void ReplicaRouter::finished(std::size_t replica, const RouteRequest& request) noexcept {
    finished(replica, request, Completion{});
}

void ReplicaRouter::finished(std::size_t replica, const RouteRequest& request, const Completion& completion) noexcept {
    const std::lock_guard lock(mutex_);
    if (!request.holds_slot || replica >= inflight_.size() || inflight_[replica] == 0) return;
    --inflight_[replica];
    auto& kv = reserved_kv_bytes_[replica];
    kv -= std::min(kv, request.kv_bytes_required);
    if (!inflight_tokens_.empty() && !(priced_ && completion.first_token_seen)) {
        auto& tokens = inflight_tokens_[replica];
        tokens -= std::min(tokens, priced_ ? prefill_work(request) : estimated_work(request));
    }
    if (completion.tokens >= 2U)
        sample(ewma_decode_[replica], completion.decode_ms / static_cast<double>(completion.tokens - 1U));
}

void ReplicaRouter::forget(std::size_t replica) noexcept {
    const std::lock_guard lock(mutex_);
    if (replica >= inflight_.size()) return;
    const std::size_t leader = member_leader_[replica];
    if (leader < group_ownership_.size()) group_ownership_[leader] = GroupOwnership{};
    group_ownership_[replica] = GroupOwnership{};
    for (auto& s : sessions_) if (s.replica_plus_one == replica + 1U) s = Session{};
    for (auto& c : chains_) {
        c.mask &= ~(1ULL << replica);
        if (!c.mask) c = Chain{};
    }
    ewma_decode_[replica] = ewma_prefill_[replica] = Estimate{};   // unmeasured, and warming up again
}

void ReplicaRouter::forget_prefix(std::uint64_t prefix_hash, std::size_t replica) noexcept {
    const std::lock_guard lock(mutex_);
    if (prefix_hash == 0U || replica >= inflight_.size()) return;
    clear_chain(prefix_hash, replica);
}

void ReplicaRouter::forget_prefix(std::string_view prompt_bytes, std::size_t replica) noexcept {
    const std::lock_guard lock(mutex_);
    if (prompt_bytes.empty() || replica >= inflight_.size()) return;
    for_each_block(prompt_bytes, [&](std::uint64_t key) {
        clear_chain(key, replica);
        return true;
    });
}

void ReplicaRouter::forget_all_prefixes(std::size_t replica) noexcept {
    const std::lock_guard lock(mutex_);
    if (replica >= inflight_.size()) return;
    for (auto& c : chains_) {
        c.mask &= ~(1ULL << replica);
        if (!c.mask) c = Chain{};
    }
}

std::uint64_t ReplicaRouter::prefix_hash(std::string_view prompt_bytes) const noexcept {
    std::uint64_t deepest = 0;
    for_each_block(prompt_bytes, [&](std::uint64_t key) {
        deepest = key;
        return true;
    });
    return deepest;
}

std::vector<std::uint64_t> ReplicaRouter::prefix_chain_hashes(std::string_view prompt_bytes) const {
    std::vector<std::uint64_t> hashes;
    for_each_block(prompt_bytes, [&](std::uint64_t key) {
        hashes.push_back(key);
        return true;
    });
    return hashes;
}

void ReplicaRouter::bind_session(std::string_view session_key, std::size_t replica) noexcept {
    const std::lock_guard lock(mutex_);
    if (session_key.empty() || replica >= inflight_.size()) return;
    bind_session_slot(session_hash(session_key), replica);
}

void ReplicaRouter::release_session(std::string_view session_key) noexcept {
    const std::lock_guard lock(mutex_);
    if (session_key.empty()) return;
    const std::uint64_t key = session_hash(session_key);
    const std::size_t first = session_set(key);
    for (std::size_t way = 0; way < session_ways_; ++way)
        if (sessions_[first + way].key == key) sessions_[first + way] = Session{};
}

std::size_t ReplicaRouter::session_replica(std::string_view session_key) const noexcept {
    const std::lock_guard lock(mutex_);
    if (session_key.empty()) return kNoReplica;
    const Session* session = find_session(session_hash(session_key));
    return session ? session->replica_plus_one - 1U : kNoReplica;
}

std::uint64_t ReplicaRouter::prefill_tokens_inflight(std::size_t replica) const noexcept {
    const std::lock_guard lock(mutex_);
    return replica < inflight_tokens_.size() ? inflight_tokens_[replica] : 0;
}

double ReplicaRouter::ewma_ms_per_token(std::size_t replica) const noexcept {
    const std::lock_guard lock(mutex_);
    return replica < ewma_decode_.size() ? ewma_decode_[replica].value : 0.0;
}

double ReplicaRouter::ewma_prefill_ms_per_ktok(std::size_t replica) const noexcept {
    const std::lock_guard lock(mutex_);
    return replica < ewma_prefill_.size() ? ewma_prefill_[replica].value : 0.0;
}

std::uint64_t ReplicaRouter::inflight(std::size_t replica) const noexcept {
    const std::lock_guard lock(mutex_);
    return replica < inflight_.size() ? inflight_[replica] : 0;
}

std::uint64_t ReplicaRouter::reserved_kv(std::size_t replica) const noexcept {
    const std::lock_guard lock(mutex_);
    return replica < reserved_kv_bytes_.size() ? reserved_kv_bytes_[replica] : 0;
}

ClusterCounters ReplicaRouter::cluster_counters() const {
    const std::lock_guard lock(mutex_);
    return cluster_;
}

RouteReason ReplicaRouter::last_reason() const noexcept {
    const std::lock_guard lock(mutex_);
    return last_reason_;
}

std::size_t ReplicaRouter::matching_blocks(std::string_view prompt_bytes, std::size_t replica) const noexcept {
    const std::lock_guard lock(mutex_);
    if (replica >= inflight_.size()) return 0;
    std::size_t depth = 0, at = 0;
    for_each_block(prompt_bytes, [&](std::uint64_t key) {
        ++at;
        const Chain* c = find_chain(key);
        if (c && ((c->mask >> replica) & 1U)) depth = at;
        return true;
    });
    return depth;
}

std::optional<ReplicaState> replica_state_from_status(std::string_view status_json, bool adaptive) {
    Json status;
    try { status = adaptive ? parse_json_unique(status_json) : parse_json(status_json); } catch (const std::exception&) { return std::nullopt; }
    if (!status.is_object()) return std::nullopt;
    ReplicaState out;
    out.context_tokens = json_u64(status.find("context_tokens"));
    const Json* instance = status.find("worker_instance_id");
    if (instance && instance->is_string()) out.worker_instance_id = instance->as_string();
    const Json* model = status.find("model");
    if (model && model->is_string()) out.model_id = model->as_string();
    const Json* execution = status.find("execution_identity");
    if (execution && execution->is_string()) out.execution_identity = execution->as_string();
    if (adaptive && status.find("cluster_status") && !status.find("cluster")) return std::nullopt;
    if (const auto* cluster = status.find("cluster"); adaptive && cluster) {
        try { out.cluster = cluster_worker_from_json(*cluster); }
        catch (const std::exception&) { return std::nullopt; }
        if (const auto* stats = status.find("cluster_status")) {
            if (!stats->find("epoch")) return std::nullopt;
            const auto* mode = stats->find("ownership");
            if (!mode || !mode->is_string() || (mode->as_string() != "joint" && mode->as_string() != "local"))
                return std::nullopt;
            out.cluster_status = Json::Object{{"ownership", mode->as_string()}};
            for (const char* key : {"epoch", "splits", "joins", "declined", "control_tx_bytes", "state_tx_bytes",
                                    "shadow_slots", "shadow_kv_bytes", "shadow_epoch"}) {
                if (const auto* counter = stats->find(key)) {
                    try {
                        if (counter->as_int() < 0) return std::nullopt;
                    } catch (const std::exception&) { return std::nullopt; }
                    out.cluster_status.set(key, *counter);
                }
            }
            const auto counter_value = [&](const char* name) {
                const auto* field = stats->find(name);
                return field ? static_cast<std::uint64_t>(field->as_int()) : 0U;
            };
            out.ownership_epoch = counter_value("epoch");
            out.joint = mode->as_string() == "joint";
            auto& c = out.capacity;
            c.shadow_slots = counter_value("shadow_slots");
            c.shadow_kv_bytes = counter_value("shadow_kv_bytes");
            c.shadow_epoch = counter_value("shadow_epoch");
            if ((c.shadow_slots || c.shadow_kv_bytes) && (!out.joint || out.cluster.rank == 0 ||
                !stats->find("shadow_epoch") || c.shadow_epoch != *out.ownership_epoch || !c.shadow_slots))
                return std::nullopt;
        } else return std::nullopt;
    }
    out.phase_prompt_rows = json_u64(status.find("phase_prompt_rows"));
    const Json* capacity = status.find("capacity");
    if (capacity && capacity->is_object()) {
        out.capacity.slots_total = json_u64(capacity->find("slots_total"));
        out.capacity.slots_busy = json_u64(capacity->find("slots_busy"));
        out.capacity.queue_depth = json_u64(capacity->find("queue_depth"));
        const Json* kv = capacity->find("kv_bytes_free");
        if (kv && kv->is_number()) out.capacity.kv_bytes_free = json_u64(kv);
        out.kv_bytes_per_token = json_u64(capacity->find("kv_bytes_per_token"));
        out.kv_bytes_total = json_u64(capacity->find("kv_bytes_total"));
    }
    if (out.capacity.shadow_slots > out.capacity.slots_busy) return std::nullopt;
    if (const Json* pc = status.find("prefix_cache"); pc && pc->is_object()) {
        if (const Json* ep = pc->find("eviction_epoch")) {
            if (const auto parsed = json_u64_exact(*ep)) out.prefix_eviction_epoch = *parsed;
        }
        if (const Json* full = pc->find("full_invalidation"); full && full->is_bool()) {
            out.prefix_full_invalidation = full->as_bool();
        }
        constexpr std::size_t kMaxEvictedEntries = 4096U;
        const auto ingest_list = [&](const Json* arr, bool allow_prompt_strings) {
            if (!arr || !arr->is_array()) return;
            if (arr->as_array().size() > kMaxEvictedEntries) {
                out.prefix_full_invalidation = true;
                return;
            }
            for (const auto& item : arr->as_array()) {
                if (const auto h = json_u64_exact(item)) {
                    if (*h != 0U) out.evicted_prefix_chains.push_back(*h);
                } else if (allow_prompt_strings && item.is_string() && !item.as_string().empty()) {
                    out.evicted_prefix_prompts.push_back(item.as_string());
                }
            }
        };
        ingest_list(pc->find("evicted_chains"), false);
        ingest_list(pc->find("evicted_digests"), true);
    }
    const Json* state = status.find("state");
    const bool refusing = state && state->is_string()
        && (state->as_string() == "failed" || state->as_string() == "draining");
    out.healthy = out.capacity.slots_total > 0 && !refusing;
    return out;
}

RouteRequest route_request_from_http(std::string_view path, std::string_view session_header,
    std::string_view body, RouteKeyStorage& storage, bool count_prompt_ids) {
    storage.session.clear();
    storage.prompt.clear();
    constexpr std::string_view sessions = "/v1/sessions/";
    if (path.starts_with(sessions)) {
        const auto rest = path.substr(sessions.size());
        storage.session = std::string(rest.substr(0, rest.find('/')));
    }
    if (storage.session.empty()) storage.session = std::string(session_header);
    Json parsed;
    bool is_json = false;
    MediaCount media;
    if (!body.empty()) {
        try { parsed = parse_json(body); is_json = parsed.is_object(); } catch (const std::exception&) {}
    }
    if (is_json) {
        if (storage.session.empty())
            for (const char* name : {"session_id", "session", "conversation_id"}) {
                const Json* v = parsed.find(name);
                if (v && v->is_string() && !v->as_string().empty()) { storage.session = v->as_string(); break; }
            }
        // Prompt order of the rendered request: tools and system come before the turns. The canonical dump makes
        // two requests that share leading messages share leading bytes, whatever the client's member order.
        // A short body that names neither "base64" nor an image part carries no media: the plain dump, as before.
        const bool may_hold_media = body.size() >= 4096U || body.find("base64") != std::string_view::npos ||
                                    body.find("image") != std::string_view::npos;
        for (const char* name : {"tools", "system", "instructions", "messages", "input", "prompt"}) {
            const Json* v = parsed.find(name);
            if (!v || v->is_null()) continue;
            if (may_hold_media) dump_route_key(*v, storage.prompt, media);
            else storage.prompt += v->dump();
        }
    } else {
        storage.prompt.assign(body);
    }
    RouteRequest out;
    out.session_key = storage.session;
    out.prompt_bytes = storage.prompt;
    out.full_prompt = !path.starts_with(sessions) && !storage.prompt.empty();
    // Text at four bytes a token; a media part at a fixed row estimate (its digest placeholder adds a few text tokens).
    const std::uint64_t media_parts = media.inline_payloads + media.remote_parts;
    out.media_parts = media_parts;
    out.estimated_tokens = out.prompt_tokens = prompt_text_bytes(storage.prompt) / 4U +
        std::min<std::uint64_t>(media_parts, std::numeric_limits<std::uint32_t>::max()) * kRouteMediaTokenEstimate;
    if (is_json) {
        // Match the completions API's token-array form. Vocabulary and
        // remaining element validation stay with the worker.
        if (count_prompt_ids && path == "/v1/completions") {
            const auto* ids = parsed.find("prompt");
            if (ids && ids->is_array() && ids->size() && ids->as_array().front().is_number()) {
                out.estimated_tokens = out.prompt_tokens = ids->size();
                // Only plain completion IDs give a known whole-prompt length.
                // Unknown request extensions can install a sampler or a selector.
                const auto* temperature = parsed.find("temperature");
                out.co_forward_eligible = storage.session.empty() && temperature && temperature->is_number() &&
                    temperature->as_double() == 0 && std::ranges::all_of(parsed.as_object(), [](const auto& member) {
                        const auto& key = member.first;
                        return key == "prompt" || key == "model" || key == "temperature" || key == "stream" ||
                               key == "max_tokens" || key == "max_completion_tokens";
                    });
            }
        }
        for (const char* key : {"max_completion_tokens", "max_output_tokens", "max_tokens"}) {
            const auto count = json_u64(parsed.find(key));
            if (count == 0) continue;
            out.estimated_tokens += std::min<std::uint64_t>(count, std::numeric_limits<std::uint32_t>::max());
            break;
        }
    }
    return out;
}

} // namespace strix::serve
