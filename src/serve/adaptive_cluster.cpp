#include "strix/serve/adaptive_cluster.hpp"
#include "strix/serve/prefix_directory.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace strix::serve {
namespace {

using Mode = ClusterExecutionMode;
constexpr std::array<std::string_view, static_cast<std::size_t>(Mode::count)> kModes{
    "local_single", "lockstep_pair", "replicated_dp", "asymmetric_dp_with_prefill_offload", "sharded_required"};

[[noreturn]] void invalid(std::string_view field) {
    throw std::invalid_argument("adaptive cluster: invalid or missing " + std::string(field));
}

void fields(const Json& object, std::initializer_list<std::string_view> names) {
    if (!object.is_object()) invalid("object");
    for (const auto& member : object.as_object())
        if (std::find(names.begin(), names.end(), member.first) == names.end()) invalid(member.first);
}

const Json& field(const Json& object, std::string_view name) {
    if (const auto* v = object.find(name)) return *v;
    invalid(name);
}

std::uint32_t count(const Json& object, std::string_view name) {
    const auto n = field(object, name).as_int();
    if (n < 0 || n > std::numeric_limits<std::uint32_t>::max()) invalid(name);
    return static_cast<std::uint32_t>(n);
}

std::string_view tier_word(profile::Name tier) {
    return profile::ProfileContract{tier, tier}.requested_word();
}

profile::Name read_tier(const Json& object) {
    const auto& word = field(object, "profile").as_string();
    for (const auto tier : {profile::Name::standard, profile::Name::fast, profile::Name::turbo})
        if (word == tier_word(tier)) return tier;
    invalid("profile");
}

bool valid_id(std::string_view s) {
    return !s.empty() && s.size() <= 4096 && s.front() != ' ' && s.back() != ' ' &&
        std::all_of(s.begin(), s.end(), [](unsigned char ch) { return ch >= 32 && ch < 127; });
}

Json prices(const std::vector<double>& curve) {
    auto values = Json::array();
    for (double ms : curve) values.push(ms);
    return values;
}

double at(const std::vector<double>& curve, std::uint64_t width) {
    return width > 0 && width <= curve.size() ? curve[static_cast<std::size_t>(width - 1)] : 0;
}

// Leave numerical headroom for multiplication by lane/token counts and
// inversion to throughput. An invalid receipt cannot become an infinite bid.
bool price_valid(double price, bool zero_allowed = false) {
    const double limit = std::sqrt(std::numeric_limits<double>::max());
    return (zero_allowed && price == 0) || (price >= 1 / limit && price <= limit);
}

} // namespace

std::string_view cluster_mode_name(ClusterExecutionMode mode) noexcept {
    const auto i = static_cast<std::size_t>(mode);
    return i < kModes.size() ? kModes[i] : "invalid";
}

void validate_cluster_policy(const ClusterPolicy& p) {
    if (!valid_id(p.execution_identity)) invalid("execution_identity");
    if (p.tier != profile::Name::standard && p.tier != profile::Name::fast && p.tier != profile::Name::turbo)
        invalid("profile");
    if (p.curve.local_ms.empty()) invalid("local_ms");
    for (double price : p.curve.local_ms)
        if (!price_valid(price)) invalid("local_ms");
    if (p.curve.lockstep_ms.size() > p.curve.local_ms.size() ||
        (!p.memory_fit_single_node && !p.curve.lockstep_ms.empty())) invalid("lockstep_ms");
    for (double price : p.curve.lockstep_ms)
        if (!price_valid(price, true)) invalid("lockstep_ms");
    if (!price_valid(p.prefill_ms_per_ktok)) invalid("prefill_ms_per_ktok");
    if (!price_valid(p.pair_setup_ms, true)) invalid("pair_setup_ms");
    if (!price_valid(p.pair_prefill_ms_per_ktok, true) ||
        (!p.memory_fit_single_node && p.pair_prefill_ms_per_ktok > 0)) invalid("pair_prefill_ms_per_ktok");
    if (!(p.min_gain >= 0 && p.min_gain < 1)) invalid("min_gain");
    if (!(p.prefix_credit >= 0 && p.prefix_credit <= 1)) invalid("prefix_credit");
    if (!p.long_prefill_tokens) invalid("long_prefill_tokens");
    if (p.arrival_gather_ms && (p.curve.lockstep_ms.size() < 2 ||
        std::none_of(p.curve.lockstep_ms.begin() + 1, p.curve.lockstep_ms.end(), [](double ms) { return ms > 0; })))
        invalid("arrival_gather_ms without joint batch prices");
}

ClusterPolicy parse_cluster_policy(const Json& j) {
    fields(j, {"version", "execution_identity", "profile", "memory_fit_single_node", "local_ms", "lockstep_ms",
               "prefill_ms_per_ktok", "long_prefill_tokens", "prefix_credit", "min_gain", "pair_setup_ms",
               "pair_prefill_ms_per_ktok", "defer_unprotected_prefill", "allow_ring_prefill_dp_decode",
               "arrival_gather_ms", "rejoin_dwell_ms"});
    if (count(j, "version") != 1) invalid("version");
    ClusterPolicy p;
    p.execution_identity = field(j, "execution_identity").as_string();
    p.tier = read_tier(j);
    p.memory_fit_single_node = field(j, "memory_fit_single_node").as_bool();
    for (const auto& value : field(j, "local_ms").as_array()) p.curve.local_ms.push_back(value.as_double());
    if (const auto* values = j.find("lockstep_ms"))
        for (const auto& value : values->as_array()) p.curve.lockstep_ms.push_back(value.as_double());
    p.prefill_ms_per_ktok = field(j, "prefill_ms_per_ktok").as_double();
    p.long_prefill_tokens = count(j, "long_prefill_tokens");
    if (j.find("rejoin_dwell_ms")) p.rejoin_dwell_ms = count(j, "rejoin_dwell_ms");
    if (j.find("arrival_gather_ms")) p.arrival_gather_ms = count(j, "arrival_gather_ms");
    p.prefix_credit = field(j, "prefix_credit").as_double();
    p.min_gain = field(j, "min_gain").as_double();
    p.pair_setup_ms = field(j, "pair_setup_ms").as_double();
    if (const auto* v = j.find("pair_prefill_ms_per_ktok")) p.pair_prefill_ms_per_ktok = v->as_double();
    if (const auto* v = j.find("defer_unprotected_prefill")) p.defer_unprotected_prefill = v->as_bool();
    if (const auto* v = j.find("allow_ring_prefill_dp_decode")) p.allow_ring_prefill_dp_decode = v->as_bool();
    validate_cluster_policy(p);
    return p;
}

Json cluster_policy_json(const ClusterPolicy& p) {
    Json::Object out{{"version", 1}, {"execution_identity", p.execution_identity}, {"profile", tier_word(p.tier)},
        {"memory_fit_single_node", p.memory_fit_single_node}, {"local_ms", prices(p.curve.local_ms)},
        {"lockstep_ms", prices(p.curve.lockstep_ms)}, {"prefill_ms_per_ktok", p.prefill_ms_per_ktok},
        {"long_prefill_tokens", std::uint64_t{p.long_prefill_tokens}}, {"prefix_credit", p.prefix_credit},
        {"rejoin_dwell_ms", std::uint64_t{p.rejoin_dwell_ms}},
        {"arrival_gather_ms", std::uint64_t{p.arrival_gather_ms}},
        {"min_gain", p.min_gain}, {"pair_setup_ms", p.pair_setup_ms},
        {"pair_prefill_ms_per_ktok", p.pair_prefill_ms_per_ktok},
        {"defer_unprotected_prefill", p.defer_unprotected_prefill}};
    if (p.allow_ring_prefill_dp_decode) out.emplace_back("allow_ring_prefill_dp_decode", true);
    return out;
}

Json cluster_worker_json(const ClusterWorker& w) {
    return Json::Object{{"group", w.group}, {"rank", std::uint64_t{w.rank}}, {"profile", tier_word(w.tier)},
        {"lockstep_slots", std::uint64_t{w.lockstep_slots}}, {"exact", w.exact}, {"can_split", w.can_split}};
}

void validate_cluster_worker(const ClusterWorker& w) {
    if (!valid_id(w.group) || w.rank > 1 || !w.lockstep_slots ||
        (w.tier != profile::Name::standard && w.tier != profile::Name::fast && w.tier != profile::Name::turbo))
        invalid("worker binding");
}

ClusterWorker cluster_worker_from_json(const Json& j) {
    ClusterWorker w;
    w.group = field(j, "group").as_string();
    w.rank = count(j, "rank");
    w.lockstep_slots = count(j, "lockstep_slots");
    w.tier = read_tier(j);
    w.exact = field(j, "exact").as_bool();
    w.can_split = field(j, "can_split").as_bool();
    validate_cluster_worker(w);
    return w;
}

ClusterCost cluster_admission_cost(const ClusterPolicy& p, const ClusterLoad& load) {
    if (p.curve.local_ms.empty()) invalid("local_ms");
    const double prefill = (load.prefill_ms_per_ktok > 0 ? load.prefill_ms_per_ktok : p.prefill_ms_per_ktok) / 1000;
    // A hit is an estimate. Leave the suffix the worker must still execute.
    const double limit = static_cast<double>(prefix_reuse_limit(load.prompt_tokens));
    const double hit = p.prefix_credit * std::clamp(load.prefix_hit_tokens, 0.0, limit);
    const double cold = static_cast<double>(load.prompt_tokens) - hit;
    const auto& curve = p.curve.local_ms;
    const double old_ms = at(curve, load.active);
    const double next_ms = at(curve, load.active + 1);
    // Beyond the calibrated range use a conservative serialized tail. Never
    // extrapolate this fallback into a joint-execution qualification.
    const double lanes = static_cast<double>(load.active);
    const double service = next_ms > 0 ? next_ms + lanes * std::max(0.0, next_ms - old_ms)
        : (1 + lanes) * std::max(load.fallback_decode_ms, curve.back());
    return {(load.pending_prefill_tokens + cold) * prefill + load.output_tokens * service, cold, hit * prefill};
}

ClusterDecision choose_cluster_mode(const ClusterPolicy& p, const ClusterDemand& d) {
    ClusterDecision result;
    result.requests = d.requests;
    result.priced_width = d.requests;
    result.prefix_saved_ms = d.prefix_saved_ms;
    auto decide = [&](Mode mode, std::string_view reason) {
        result.mode = mode;
        result.reason = reason;
        return result;
    };
    if (!p.memory_fit_single_node) return decide(Mode::sharded_required, "resident_group");
    if (!d.requests) return result;
    const auto priced = d.priced_width();
    result.priced_width = priced;
    const bool multiple = priced > 1;
    const auto local = [&](std::uint64_t n) { return at(p.curve.local_ms, n); };
    const auto rate = [&](std::uint64_t n) { return local(n) > 0 ? 1000 * static_cast<double>(n) / local(n) : 0; };
    // No convexity assumption. Bound the search by the calibration even
    // when the demand counter has saturated. The single-worker alternative
    // is compared separately below.
    const auto limit = std::min<std::uint64_t>(d.local_limits[0], p.curve.local_ms.size());
    for (std::uint64_t a = multiple ? 1 : 0; a <= limit && a < priced; ++a) {
        const auto b = priced - a;
        if (b > d.local_limits[1] || local(b) <= 0) continue;
        const double throughput = rate(a) + rate(b);
        const double worst = std::max(local(a), local(b));
        if (throughput > result.dp_tokens_s || (throughput == result.dp_tokens_s && worst < result.dp_worst_ms)) {
            result.dp_tokens_s = throughput;
            result.dp_worst_ms = worst;
        }
    }
    const bool single_fits = priced <= std::max(d.local_limits[0], d.local_limits[1]);
    if (result.dp_tokens_s <= 0 && single_fits) {
        result.dp_tokens_s = rate(priced);
        result.dp_worst_ms = local(priced);
    }
    result.pair_ms = at(p.curve.lockstep_ms, priced);
    const double width = static_cast<double>(priced);
    if (result.pair_ms > 0) result.pair_tokens_s = 1000 * width / result.pair_ms;
    const Mode independent = multiple ? Mode::replicated_dp : Mode::local_single;
    if (d.prefill_pressure && multiple) return decide(Mode::asymmetric_dp_with_prefill_offload, "protect_decode");
    // Advisory decoupled window_ring prefill check (independent of decode rejoin).
    // ReplicaProxy::place still dispatches local until the worker execution protocol
    // supports reserving the peer for ring prefill with independent decode.
    const bool ring_eligible = p.allow_ring_prefill_dp_decode && d.requests == 1 && !multiple &&
        d.prompt_tokens >= p.long_prefill_tokens && p.pair_prefill_ms_per_ktok > 0 &&
        !p.curve.lockstep_ms.empty() && p.curve.lockstep_ms.front() > 0 &&
        (d.ring_prefill_capable || d.lockstep_capable) &&
        (p.tier != profile::Name::standard || d.lockstep_exact) && d.can_split;
    const double local_prefill = d.local_prefill_ms_per_ktok > 0 ? d.local_prefill_ms_per_ktok : p.prefill_ms_per_ktok;
    const double pair_prefill = p.pair_prefill_ms_per_ktok > 0 ? p.pair_prefill_ms_per_ktok : local_prefill;
    const auto maybe_ring_prefill = [&]() -> bool {
        if (!ring_eligible) return false;
        const double local_prefill_ms = local_prefill * d.prompt_tokens / 1000;
        const double ring_prefill_ms = (d.pair_active ? 0 : p.pair_setup_ms) + d.prefix_saved_ms +
            pair_prefill * d.prompt_tokens / 1000;
        return ring_prefill_ms * (1 + p.min_gain) < local_prefill_ms;
    };
    if (!d.lockstep_capable) {
        if (maybe_ring_prefill()) {
            result.prefill_ring = true;
            return decide(independent, "ring_prefill_dp_decode");
        }
        return decide(independent, "independent_workers");
    }
    if (p.tier == profile::Name::standard && !d.lockstep_exact) return decide(independent, "exact_required");
    if (!d.can_split) return decide(independent, "unbound_split");
    if (result.dp_tokens_s <= 0 || result.pair_ms <= 0 || local(priced) <= 0) return decide(independent, "unpriced_width");
    // A burst may reach the backend one admission at a time. Never use a
    // projected win to cross a missing or losing single-worker price.
    for (auto c = d.requests; c < priced; ++c) {
        const double joint = at(p.curve.lockstep_ms, c);
        if (joint <= 0 || joint >= local(c)) return decide(independent, "unqualified_ramp");
    }
    if (d.prompt_tokens >= p.long_prefill_tokens && p.pair_prefill_ms_per_ktok <= 0)
        return decide(independent, "unpriced_long_prefill");

    // Odd DP cohorts progress asynchronously. Compare against both their
    // aggregate rate and their slowest user, and against a single full cohort.
    const double independent_ms = std::min(result.dp_worst_ms, 1000 * width / result.dp_tokens_s);
    const double target = single_fits ? std::min(local(priced), independent_ms) : independent_ms;
    const double arrivals = static_cast<double>(priced - d.requests + 1);
    // Charge a serial prompt per arrival on the pair. Two independent
    // workers can run their equal-sized prompts concurrently.
    const double prefill_delta = (arrivals * pair_prefill - std::ceil(arrivals / 2) * local_prefill) *
        d.prompt_tokens / 1000;
    const double switch_ms = (d.pair_active ? 0 : p.pair_setup_ms) + d.prefix_saved_ms + prefill_delta;
    const double price = result.pair_ms + switch_ms / std::max(1.0, d.output_tokens);
    // Prefill savings cannot qualify a losing decode partition. When opted in,
    // allow advisory decoupled window_ring prefill with independent decode if
    // the peer is idle and ring prefill wins after setup and prefix costs.
    const bool decode_loses = (single_fits && result.pair_ms >= local(priced)) ||
        result.pair_ms > target * (1 + p.min_gain);
    if (decode_loses) {
        if (maybe_ring_prefill()) {
            result.prefill_ring = true;
            return decide(independent, "ring_prefill_dp_decode");
        }
        if (single_fits && result.pair_ms >= local(priced)) return decide(independent, "one_worker_faster");
        return decide(independent, "independent_gain");
    }
    if (price * (1 + p.min_gain) < target)
        return decide(Mode::lockstep_pair, priced > d.requests ? "batch_gain" : "pair_gain");
    if (price <= target * (1 + p.min_gain)) {
        if (!d.pair_active && maybe_ring_prefill()) {
            result.prefill_ring = true;
            return decide(independent, "ring_prefill_dp_decode");
        }
        result.held = true;
        return decide(d.pair_active ? Mode::lockstep_pair : independent, "deadband");
    }
    if (maybe_ring_prefill()) {
        result.prefill_ring = true;
        return decide(independent, "ring_prefill_dp_decode");
    }
    return decide(independent, "independent_gain");
}

void ClusterCounters::record(const ClusterDecision& decision) noexcept {
    if (decision.mode == Mode::count) return;
    if (last.requests && last.mode != decision.mode) ++changes;
    if (decision.held) ++held;
    ++decisions[static_cast<std::size_t>(decision.mode)];
    last = decision;
}

Json ClusterCounters::json() const {
    auto totals = Json::object();
    for (std::size_t i = 0; i < decisions.size(); ++i) totals.set(std::string(kModes[i]), decisions[i]);
    Json::Object last_obj{{"mode", cluster_mode_name(last.mode)}, {"reason", last.reason},
        {"requests", last.requests}, {"priced_width", last.priced_width},
        {"dp_tokens_s", last.dp_tokens_s}, {"pair_tokens_s", last.pair_tokens_s},
        {"dp_worst_ms", last.dp_worst_ms}, {"pair_ms", last.pair_ms}, {"prefix_saved_ms", last.prefix_saved_ms},
        {"independent_marginal_ms", last.marginal_ms}, {"uncached_tokens", last.uncached_tokens},
        {"selected", static_cast<std::uint64_t>(last.selected)}};
    if (last.prefill_ring) last_obj.emplace_back("prefill_ring", true);
    return Json::Object{{"decisions", totals}, {"changes", changes}, {"held", held},
        {"prefill_deferral_attempts", prefill_deferrals}, {"last", std::move(last_obj)}};
}

} // namespace strix::serve
