#include "strix/serve/adaptive_cluster.hpp"
#include "strix/serve/prefix_directory.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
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

std::uint64_t mask_u64(const Json& object, std::string_view name) {
    const auto& v = field(object, name);
    if (!v.is_number()) invalid(name);
    const auto& text = v.number_source();
    std::uint64_t out = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), out);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) invalid(name);
    return out;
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

bool has_batch_price(const std::vector<double>& curve) {
    return curve.size() >= 2 &&
        std::any_of(curve.begin() + 1, curve.end(), [](double ms) { return ms > 0; });
}

} // namespace

std::string_view cluster_mode_name(ClusterExecutionMode mode) noexcept {
    const auto i = static_cast<std::size_t>(mode);
    return i < kModes.size() ? kModes[i] : "invalid";
}

std::vector<std::string_view> cluster_price_warnings(const ClusterPolicy& p) {
    std::vector<std::string_view> warnings;
    if (!p.memory_fit_single_node) return warnings;
    const auto priced_single = [](const auto& curve) { return !curve.empty() && curve.front() > 0; };
    const bool tp = p.curve.tp_cliques.empty() ? priced_single(p.curve.lockstep_ms) :
        std::any_of(p.curve.tp_cliques.begin(), p.curve.tp_cliques.end(),
                    [&](const CliqueCurve& c) { return priced_single(c.step_ms); });
    if (!tp) warnings.emplace_back("unpriced_width: missing width-one TP price, using independent decode at width one");
    if (p.pair_prefill_ms_per_ktok <= 0 && (!p.allow_ring_prefill_dp_decode || p.curve.ring_curves.empty()))
        warnings.emplace_back("unpriced_long_prefill: no joint or enabled ring prefill price, using local prefill");
    return warnings;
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
    if (p.curve.worker_local_ms.size() > kMaxClusterWorkers) invalid("worker_local_ms");
    for (const auto& worker_curve : p.curve.worker_local_ms) {
        for (double price : worker_curve)
            if (!price_valid(price, true)) invalid("worker_local_ms");
    }
    if (!p.memory_fit_single_node && !p.curve.tp_cliques.empty()) invalid("tp_cliques");
    for (const auto& clique : p.curve.tp_cliques) {
        if (std::popcount(clique.member_mask) < 2 || clique.step_ms.size() > p.curve.local_ms.size())
            invalid("tp_cliques");
        for (double price : clique.step_ms)
            if (!price_valid(price, true)) invalid("tp_cliques");
    }
    if (!p.memory_fit_single_node && !p.curve.ring_curves.empty()) invalid("ring_curves");
    for (const auto& rc : p.curve.ring_curves) {
        if (rc.world < 2U || rc.world > kMaxClusterWorkers || rc.windows < 2U || rc.width == 0U ||
            !price_valid(rc.ring_ms) ||
            (rc.member_mask != 0U && static_cast<std::uint32_t>(std::popcount(rc.member_mask)) != rc.world))
            invalid("ring_curves");
    }
    if (!price_valid(p.prefill_ms_per_ktok)) invalid("prefill_ms_per_ktok");
    if (!price_valid(p.pair_setup_ms, true)) invalid("pair_setup_ms");
    if (!price_valid(p.ring_peer_opportunity_ms, true)) invalid("ring_peer_opportunity_ms");
    if (!price_valid(p.pair_prefill_ms_per_ktok, true) ||
        (!p.memory_fit_single_node && p.pair_prefill_ms_per_ktok > 0)) invalid("pair_prefill_ms_per_ktok");
    if (!(p.min_gain >= 0 && p.min_gain < 1)) invalid("min_gain");
    if (!(p.prefix_credit >= 0 && p.prefix_credit <= 1)) invalid("prefix_credit");
    if (!p.long_prefill_tokens) invalid("long_prefill_tokens");
    const bool joint_batch = has_batch_price(p.curve.lockstep_ms) ||
        std::any_of(p.curve.tp_cliques.begin(), p.curve.tp_cliques.end(),
                    [](const CliqueCurve& c) { return has_batch_price(c.step_ms); });
    if (p.arrival_gather_ms && !joint_batch)
        invalid("arrival_gather_ms without joint batch prices");
}

ClusterPolicy parse_cluster_policy(const Json& j) {
    fields(j, {"version", "execution_identity", "profile", "memory_fit_single_node", "local_ms", "lockstep_ms",
               "worker_local_ms", "tp_cliques", "ring_curves", "prefill_ms_per_ktok", "long_prefill_tokens",
               "prefix_credit", "min_gain", "pair_setup_ms", "pair_prefill_ms_per_ktok", "defer_unprotected_prefill",
               "allow_ring_prefill_dp_decode", "ring_peer_opportunity_ms", "arrival_gather_ms", "rejoin_dwell_ms"});
    if (count(j, "version") != 1) invalid("version");
    ClusterPolicy p;
    p.execution_identity = field(j, "execution_identity").as_string();
    p.tier = read_tier(j);
    p.memory_fit_single_node = field(j, "memory_fit_single_node").as_bool();
    for (const auto& value : field(j, "local_ms").as_array()) p.curve.local_ms.push_back(value.as_double());
    if (const auto* values = j.find("lockstep_ms"))
        for (const auto& value : values->as_array()) p.curve.lockstep_ms.push_back(value.as_double());
    if (const auto* workers = j.find("worker_local_ms")) {
        for (const auto& row : workers->as_array()) {
            std::vector<double> curve;
            for (const auto& value : row.as_array()) curve.push_back(value.as_double());
            p.curve.worker_local_ms.push_back(std::move(curve));
        }
    }
    if (const auto* cliques = j.find("tp_cliques")) {
        for (const auto& item : cliques->as_array()) {
            fields(item, {"member_mask", "step_ms"});
            CliqueCurve clique;
            clique.member_mask = mask_u64(item, "member_mask");
            for (const auto& value : field(item, "step_ms").as_array()) clique.step_ms.push_back(value.as_double());
            p.curve.tp_cliques.push_back(std::move(clique));
        }
    }
    if (const auto* rings = j.find("ring_curves")) {
        for (const auto& item : rings->as_array()) {
            fields(item, {"world", "windows", "width", "ring_ms", "member_mask"});
            RingCurve rc;
            rc.world = count(item, "world");
            rc.windows = count(item, "windows");
            rc.width = count(item, "width");
            rc.ring_ms = field(item, "ring_ms").as_double();
            if (item.find("member_mask")) rc.member_mask = mask_u64(item, "member_mask");
            p.curve.ring_curves.push_back(rc);
        }
    }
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
    if (const auto* v = j.find("ring_peer_opportunity_ms")) p.ring_peer_opportunity_ms = v->as_double();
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
    if (p.ring_peer_opportunity_ms > 0) out.emplace_back("ring_peer_opportunity_ms", p.ring_peer_opportunity_ms);
    if (!p.curve.worker_local_ms.empty()) {
        auto workers = Json::array();
        for (const auto& row : p.curve.worker_local_ms) workers.push(prices(row));
        out.emplace_back("worker_local_ms", std::move(workers));
    }
    if (!p.curve.tp_cliques.empty()) {
        auto cliques = Json::array();
        for (const auto& clique : p.curve.tp_cliques) {
            cliques.push(Json::Object{{"member_mask", clique.member_mask}, {"step_ms", prices(clique.step_ms)}});
        }
        out.emplace_back("tp_cliques", std::move(cliques));
    }
    if (!p.curve.ring_curves.empty()) {
        auto rings = Json::array();
        for (const auto& rc : p.curve.ring_curves) {
            Json::Object row{{"world", std::uint64_t{rc.world}}, {"windows", std::uint64_t{rc.windows}},
                             {"width", std::uint64_t{rc.width}}, {"ring_ms", rc.ring_ms}};
            if (rc.member_mask != 0U) row.emplace_back("member_mask", rc.member_mask);
            rings.push(std::move(row));
        }
        out.emplace_back("ring_curves", std::move(rings));
    }
    return out;
}

Json cluster_worker_json(const ClusterWorker& w) {
    return Json::Object{{"group", w.group}, {"rank", std::uint64_t{w.rank}}, {"profile", tier_word(w.tier)},
        {"lockstep_slots", std::uint64_t{w.lockstep_slots}}, {"exact", w.exact}, {"can_split", w.can_split}};
}

void validate_cluster_worker(const ClusterWorker& w) {
    if (!valid_id(w.group) || w.rank >= kMaxClusterWorkers || !w.lockstep_slots ||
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
    const std::vector<double>* curve_ptr = &p.curve.local_ms;
    if (load.worker_index < p.curve.worker_local_ms.size()) {
        const auto& wc = p.curve.worker_local_ms[load.worker_index];
        if (wc.empty()) return {std::numeric_limits<double>::infinity(), cold, hit * prefill};
        curve_ptr = &wc;
    }
    const auto& curve = *curve_ptr;
    const double old_ms = at(curve, load.active);
    const double next_ms = at(curve, load.active + 1);
    if (load.active + 1 <= curve.size() && !(next_ms > 0))
        return {std::numeric_limits<double>::infinity(), cold, hit * prefill};
    // Beyond the calibrated range use a conservative serialized tail. Never
    // extrapolate this fallback into a joint-execution qualification.
    const double lanes = static_cast<double>(load.active);
    const double tail_ms = curve.back() > 0 ? curve.back() : p.curve.local_ms.back();
    const double service = next_ms > 0 ? next_ms + lanes * std::max(0.0, next_ms - old_ms)
        : (1 + lanes) * std::max(load.fallback_decode_ms, tail_ms);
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

    // Determine effective worker count N in [1, kMaxClusterWorkers].
    std::size_t n = d.local_limits.size();
    if (p.curve.worker_local_ms.size() > n) n = p.curve.worker_local_ms.size();
    if (d.active_workers_mask != 0) {
        const auto highest = 64U - static_cast<std::size_t>(std::countl_zero(d.active_workers_mask));
        if (highest > n) n = highest;
    }
    if (d.lockstep_eligible_mask != 0) {
        const auto highest = 64U - static_cast<std::size_t>(std::countl_zero(d.lockstep_eligible_mask));
        if (highest > n) n = highest;
    }
    if (n == 0) n = 2;
    if (n > kMaxClusterWorkers) n = kMaxClusterWorkers;
    result.worker_count = static_cast<std::uint32_t>(n);

    const bool default_limits = !d.local_limits.empty() &&
        std::all_of(d.local_limits.begin(), d.local_limits.end(), [](std::uint64_t v) { return v == UINT64_MAX; });
    const auto limit_w = [&](std::size_t r) -> std::uint64_t {
        if (r < d.local_limits.size()) return d.local_limits[r];
        return default_limits ? UINT64_MAX : 0U;
    };
    const std::uint64_t all_mask = (n == kMaxClusterWorkers) ? ~std::uint64_t{0} : ((1ULL << n) - 1ULL);
    const std::uint64_t active_mask = d.active_workers_mask ? (d.active_workers_mask & all_mask) : all_mask;

    const auto worker_curve = [&](std::size_t r) -> const std::vector<double>& {
        if (!p.curve.worker_local_ms.empty()) {
            static const std::vector<double> kEmpty;
            return r < p.curve.worker_local_ms.size() ? p.curve.worker_local_ms[r] : kEmpty;
        }
        return p.curve.local_ms;
    };
    const auto local_w = [&](std::size_t r, std::uint64_t w) -> double {
        if (r >= n || !((active_mask >> r) & 1U)) return 0.0;
        return at(worker_curve(r), w);
    };
    const auto rate_w = [&](std::size_t r, std::uint64_t w) -> double {
        const double ms = local_w(r, w);
        return ms > 0.0 ? 1000.0 * static_cast<double>(w) / ms : 0.0;
    };
    const auto fastest_local = [&](std::uint64_t w, bool check_limit, std::size_t* out_rank = nullptr) -> double {
        double best_ms = 0.0;
        std::size_t best_r = 0;
        for (std::size_t r = 0; r < n; ++r) {
            if (!((active_mask >> r) & 1U)) continue;
            if (check_limit && w > limit_w(r)) continue;
            const double ms = local_w(r, w);
            if (ms > 0.0 && (best_ms <= 0.0 || ms < best_ms)) {
                best_ms = ms;
                best_r = r;
            }
        }
        if (out_rank) *out_rank = best_r;
        return best_ms;
    };

    const double single_ms = fastest_local(priced, true, &result.fastest_single);
    const bool single_fits = single_ms > 0.0;
    const double fastest_unbounded = fastest_local(priced, false);

    // Collect local-capable active workers.
    std::vector<std::size_t> local_ranks;
    local_ranks.reserve(n);
    std::uint64_t local_capable_mask = 0;
    for (std::size_t r = 0; r < n; ++r) {
        if (!((active_mask >> r) & 1U)) continue;
        if (limit_w(r) == 0 || worker_curve(r).empty() || local_w(r, 1) <= 0.0) continue;
        local_ranks.push_back(r);
        local_capable_mask |= 1ULL << r;
    }

    // Independent DP assignment across N workers:
    // - For C == 1: single fastest worker r_fast.
    // - For 2 local-capable workers: exact 2-way search (no convexity assumption, preserves N==2 bit-for-bit).
    // - For N >= 3: exact small-cohort allocation, greedy marginal throughput for larger cohorts.
    if (!multiple) {
        if (single_fits) {
            result.dp_tokens_s = rate_w(result.fastest_single, 1);
            result.dp_worst_ms = single_ms;
            result.dp_lanes[result.fastest_single] = 1U;
            result.dp_active_mask = 1ULL << result.fastest_single;
        }
    } else if (local_ranks.size() == 2U) {
        const std::size_t r0 = local_ranks[0], r1 = local_ranks[1];
        const auto limit0 = std::min<std::uint64_t>(limit_w(r0), worker_curve(r0).size());
        std::uint64_t best_a = 0, best_b = 0;
        for (std::uint64_t a = 1; a <= limit0 && a < priced; ++a) {
            const auto b = priced - a;
            if (b > limit_w(r1) || local_w(r0, a) <= 0.0 || local_w(r1, b) <= 0.0) continue;
            const double throughput = rate_w(r0, a) + rate_w(r1, b);
            const double worst = std::max(local_w(r0, a), local_w(r1, b));
            if (throughput > result.dp_tokens_s || (throughput == result.dp_tokens_s && worst < result.dp_worst_ms)) {
                result.dp_tokens_s = throughput;
                result.dp_worst_ms = worst;
                best_a = a;
                best_b = b;
            }
        }
        if (result.dp_tokens_s > 0.0) {
            result.dp_lanes[r0] = static_cast<std::uint32_t>(std::min<std::uint64_t>(best_a, UINT32_MAX));
            result.dp_lanes[r1] = static_cast<std::uint32_t>(std::min<std::uint64_t>(best_b, UINT32_MAX));
            result.dp_active_mask = (1ULL << r0) | (1ULL << r1);
        } else if (single_fits) {
            result.dp_tokens_s = rate_w(result.fastest_single, priced);
            result.dp_worst_ms = single_ms;
            result.dp_lanes[result.fastest_single] = static_cast<std::uint32_t>(std::min<std::uint64_t>(priced, UINT32_MAX));
            result.dp_active_mask = 1ULL << result.fastest_single;
        }
    } else if (local_ranks.size() >= 3U) {
        std::uint64_t total_cap = 0;
        std::array<std::uint64_t, kMaxClusterWorkers> caps{};
        for (const std::size_t r : local_ranks) {
            caps[r] = std::min<std::uint64_t>(limit_w(r), worker_curve(r).size());
            total_cap += std::min(caps[r], ~std::uint64_t{0} - total_cap);
        }
        if (priced <= total_cap) {
            std::array<std::uint64_t, kMaxClusterWorkers> alloc{};
            bool feasible = true;
            // A measured width can follow a gap or a poor marginal gain. Price complete
            // batches independently. Bound the quadratic search for large queues.
            constexpr std::size_t exact_limit = 16;
            if (priced <= exact_limit) {
                std::array<double, exact_limit + 1> rates{}, worst_ms{};
                std::array<std::array<std::uint8_t, exact_limit + 1>, kMaxClusterWorkers> take{};
                const auto width = static_cast<std::size_t>(priced);
                for (const auto r : local_ranks) {
                    // Descend so each predecessor uses only earlier workers.
                    for (auto total = width; total > 0; --total) {
                        for (std::size_t w = 1; w <= total && w <= caps[r]; ++w) {
                            const auto prev = total - w;
                            if (prev && rates[prev] == 0) continue;
                            const double ms = local_w(r, w);
                            if (!(ms > 0)) continue;
                            const double rate = rates[prev] + rate_w(r, w);
                            const double worst = std::max(worst_ms[prev], ms);
                            if (rate > rates[total] || (rate == rates[total] && worst < worst_ms[total])) {
                                rates[total] = rate;
                                worst_ms[total] = worst;
                                take[r][total] = static_cast<std::uint8_t>(w);
                            }
                        }
                    }
                }
                feasible = rates[width] > 0;
                auto remaining = width;
                for (auto i = local_ranks.size(); i > 0 && feasible; --i) {
                    const auto r = local_ranks[i - 1];
                    alloc[r] = take[r][remaining];
                    remaining -= static_cast<std::size_t>(alloc[r]);
                }
            } else for (std::uint64_t step = 0; step < priced; ++step) {
                std::size_t best_r = kMaxClusterWorkers;
                double best_gain = -std::numeric_limits<double>::infinity();
                double best_next_ms = std::numeric_limits<double>::infinity();
                for (const std::size_t r : local_ranks) {
                    if (alloc[r] >= caps[r]) continue;
                    const double next_ms = local_w(r, alloc[r] + 1U);
                    if (!(next_ms > 0.0)) continue;
                    const double gain = rate_w(r, alloc[r] + 1U) - (alloc[r] > 0 ? rate_w(r, alloc[r]) : 0.0);
                    const bool better = best_r == kMaxClusterWorkers || gain > best_gain ||
                        (gain == best_gain && (next_ms < best_next_ms ||
                         (next_ms == best_next_ms && (alloc[r] < alloc[best_r] ||
                          (alloc[r] == alloc[best_r] && r < best_r)))));
                    if (better) {
                        best_r = r;
                        best_gain = gain;
                        best_next_ms = next_ms;
                    }
                }
                if (best_r == kMaxClusterWorkers) { feasible = false; break; }
                ++alloc[best_r];
            }
            if (feasible) {
                double total_rate = 0.0;
                double worst = 0.0;
                std::uint64_t used_mask = 0;
                for (const std::size_t r : local_ranks) {
                    if (alloc[r] == 0) continue;
                    total_rate += rate_w(r, alloc[r]);
                    worst = std::max(worst, local_w(r, alloc[r]));
                    result.dp_lanes[r] = static_cast<std::uint32_t>(std::min<std::uint64_t>(alloc[r], UINT32_MAX));
                    used_mask |= 1ULL << r;
                }
                result.dp_tokens_s = total_rate;
                result.dp_worst_ms = worst;
                result.dp_active_mask = used_mask;
            }
        }
        if (result.dp_tokens_s <= 0.0 && single_fits) {
            result.dp_tokens_s = rate_w(result.fastest_single, priced);
            result.dp_worst_ms = single_ms;
            result.dp_lanes[result.fastest_single] = static_cast<std::uint32_t>(std::min<std::uint64_t>(priced, UINT32_MAX));
            result.dp_active_mask = 1ULL << result.fastest_single;
        }
    } else if (single_fits) {
        result.dp_tokens_s = rate_w(result.fastest_single, priced);
        result.dp_worst_ms = single_ms;
        result.dp_lanes[result.fastest_single] = static_cast<std::uint32_t>(std::min<std::uint64_t>(priced, UINT32_MAX));
        result.dp_active_mask = 1ULL << result.fastest_single;
    }

    // Best clique TP(K) selection.
    const std::uint64_t lockstep_mask = d.lockstep_eligible_mask
        ? (d.lockstep_eligible_mask & active_mask)
        : (d.lockstep_capable ? active_mask : 0U);
    const auto ramp_ok = [&](const std::vector<double>& curve) {
        for (auto c = d.requests; c < priced; ++c) {
            const double joint = at(curve, c);
            const double single_c = fastest_local(c, false);
            if (joint <= 0.0 || (single_c > 0.0 && joint >= single_c)) return false;
        }
        return true;
    };

    std::uint64_t best_clique_mask = 0;
    const std::vector<double>* best_clique_curve = nullptr;
    double best_clique_ms = 0.0;
    bool ramp_rejected = false;

    const auto consider_clique = [&](std::uint64_t mask, const std::vector<double>& curve, bool check_ramp) {
        const int k = std::popcount(mask);
        if (k < 2) return;
        const double ms = at(curve, priced);
        if (!(ms > 0.0)) return;
        if (check_ramp && !ramp_ok(curve)) { ramp_rejected = true; return; }
        const int best_k = std::popcount(best_clique_mask);
        const bool better = !best_clique_curve || ms < best_clique_ms ||
            (ms == best_clique_ms && (k < best_k || (k == best_k && mask < best_clique_mask)));
        if (better) {
            best_clique_ms = ms;
            best_clique_mask = mask;
            best_clique_curve = &curve;
        }
    };

    if (!p.curve.tp_cliques.empty()) {
        if (d.lockstep_eligible_mask != 0) {
            // A bound runtime cluster.group is all-or-nothing: match only the exact group mask.
            if (lockstep_mask == d.lockstep_eligible_mask && std::popcount(lockstep_mask) >= 2) {
                for (const auto& clique : p.curve.tp_cliques) {
                    if (clique.member_mask != lockstep_mask) continue;
                    consider_clique(clique.member_mask, clique.step_ms, d.lockstep_capable);
                }
            }
        } else {
            const std::uint64_t eval_mask = lockstep_mask ? lockstep_mask : active_mask;
            for (const auto& clique : p.curve.tp_cliques) {
                if ((clique.member_mask & eval_mask) != clique.member_mask) continue;
                consider_clique(clique.member_mask, clique.step_ms, d.lockstep_capable);
            }
        }
        if (!best_clique_curve && !d.lockstep_capable && !p.curve.lockstep_ms.empty()) {
            best_clique_ms = at(p.curve.lockstep_ms, priced);
        }
    } else {
        const std::uint64_t mask = d.lockstep_eligible_mask
            ? (lockstep_mask == d.lockstep_eligible_mask ? lockstep_mask : 0U)
            : (lockstep_mask ? lockstep_mask : active_mask);
        if (std::popcount(mask) >= 2) {
            consider_clique(mask, p.curve.lockstep_ms, false);
        } else if (!d.lockstep_capable) {
            best_clique_ms = at(p.curve.lockstep_ms, priced);
        }
    }

    result.pair_ms = best_clique_ms;
    const double width = static_cast<double>(priced);
    if (result.pair_ms > 0) result.pair_tokens_s = 1000 * width / result.pair_ms;
    const Mode independent = multiple ? Mode::replicated_dp : Mode::local_single;

    // HYBRID_PD(D_mask, P_mask) hint when prefill pressure overlaps concurrent decode.
    if (d.prefill_pressure && multiple) {
        std::uint64_t d_mask = 0;
        std::uint64_t p_mask = 0;
        if (std::popcount(local_capable_mask) >= 2) {
            const auto prefill_speed = [&](std::size_t r) {
                if (r < d.worker_prefill_ms_per_ktok.size() && d.worker_prefill_ms_per_ktok[r] > 0.0)
                    return d.worker_prefill_ms_per_ktok[r];
                return d.local_prefill_ms_per_ktok > 0.0 ? d.local_prefill_ms_per_ktok : p.prefill_ms_per_ktok;
            };
            const auto inflight_of = [&](std::size_t r) -> std::uint64_t {
                return r < d.worker_inflight.size() ? d.worker_inflight[r] : 0U;
            };
            const std::uint64_t busy_local_mask = d.decode_busy_mask & local_capable_mask;
            if (busy_local_mask != 0) {
                d_mask = busy_local_mask;
                const std::uint64_t idle_candidates =
                    (d.prefill_capable_mask ? d.prefill_capable_mask : local_capable_mask) &
                    local_capable_mask & ~d_mask;
                p_mask = idle_candidates;
                if (p_mask == 0) {
                    // All local-capable workers are busy: designate one prefill-offload worker
                    // (fastest prefill, tie-break fewest inflight, then slowest local decode).
                    std::size_t best_p = local_ranks.back();
                    for (const std::size_t r : local_ranks) {
                        const bool better = prefill_speed(r) < prefill_speed(best_p) ||
                            (prefill_speed(r) == prefill_speed(best_p) &&
                             (inflight_of(r) < inflight_of(best_p) ||
                              (inflight_of(r) == inflight_of(best_p) &&
                               (local_w(r, 1) > local_w(best_p, 1) ||
                                (local_w(r, 1) == local_w(best_p, 1) && r > best_p)))));
                        if (better) best_p = r;
                    }
                    p_mask = 1ULL << best_p;
                    d_mask = local_capable_mask & ~p_mask;
                }
            } else if (d.prefill_capable_mask != 0 &&
                       (d.prefill_capable_mask & local_capable_mask) != 0 &&
                       (d.prefill_capable_mask & local_capable_mask) != local_capable_mask) {
                p_mask = d.prefill_capable_mask & local_capable_mask;
                d_mask = local_capable_mask & ~p_mask;
            } else {
                // Choose the best prefill-offload worker (fastest explicit prefill if supplied,
                // otherwise slowest decoder so fastest decode nodes stay in D_mask).
                std::size_t best_p = local_ranks.back();
                const bool has_prefill_speeds = !d.worker_prefill_ms_per_ktok.empty();
                for (const std::size_t r : local_ranks) {
                    bool better = false;
                    if (has_prefill_speeds) {
                        better = prefill_speed(r) < prefill_speed(best_p) ||
                            (prefill_speed(r) == prefill_speed(best_p) &&
                             (local_w(r, 1) > local_w(best_p, 1) ||
                              (local_w(r, 1) == local_w(best_p, 1) && r > best_p)));
                    } else {
                        better = local_w(r, 1) > local_w(best_p, 1) ||
                            (local_w(r, 1) == local_w(best_p, 1) && r > best_p);
                    }
                    if (better) best_p = r;
                }
                p_mask = 1ULL << best_p;
                d_mask = local_capable_mask & ~p_mask;
            }
        }
        // An idle prefiller costs no active decoder. When borrowing a busy
        // worker, reprice the same cohort on D with the same capacity and
        // sparse-curve rules. Clearing pressure bounds this to one extra pass.
        std::string_view reason = "protect_decode";
        if (d_mask && (p_mask & d.decode_busy_mask)) {
            auto remaining = priced;
            for (const auto r : local_ranks)
                if ((d_mask >> r) & 1U) remaining -= std::min(remaining, limit_w(r));
            if (remaining) return decide(independent, "offload_capacity");

            auto reduced = d;
            reduced.prefill_pressure = false;
            reduced.lockstep_capable = false;
            reduced.active_workers_mask = d_mask;
            const auto offload = choose_cluster_mode(p, reduced);
            if (offload.dp_tokens_s > 0 && result.dp_tokens_s > 0) {
                if (result.dp_tokens_s > offload.dp_tokens_s)
                    return decide(independent, "keep_decode_faster");
                reason = "offload_preserves_decode";
            } else {
                reason = "unpriced_offload";
            }
        }
        result.decode_mask = d_mask;
        result.prefill_mask = p_mask;
        return decide(Mode::asymmetric_dp_with_prefill_offload, reason);
    }

    // Decoupled window_ring prefill check (independent of decode rejoin).
    // When measured (N, K, W) ring_curves are supplied, evaluate using the exact Opus formula:
    // K = ceil(prompt_tokens / W) >= 2, slowest participating rank pacing, odd-window ceil(K / N)
    // ceiling penalty, setup + prefix cost, and peer opportunity cost. When ring_curves is empty,
    // fall back cleanly to the linear pair_prefill_ms_per_ktok rule.
    const bool has_ring_table = !p.curve.ring_curves.empty();
    const bool has_lockstep_w1 = (!p.curve.lockstep_ms.empty() && p.curve.lockstep_ms.front() > 0) ||
        std::any_of(p.curve.tp_cliques.begin(), p.curve.tp_cliques.end(),
                    [](const CliqueCurve& c) { return !c.step_ms.empty() && c.step_ms.front() > 0; });
    const bool ring_eligible = p.allow_ring_prefill_dp_decode && d.requests == 1 && !multiple &&
        d.prompt_tokens >= p.long_prefill_tokens &&
        (has_ring_table ? true : (p.pair_prefill_ms_per_ktok > 0 && has_lockstep_w1)) &&
        (d.ring_prefill_capable || d.lockstep_capable) &&
        (p.tier != profile::Name::standard || d.lockstep_exact) && d.can_split;
    const double local_prefill = d.local_prefill_ms_per_ktok > 0 ? d.local_prefill_ms_per_ktok : p.prefill_ms_per_ktok;
    const double pair_prefill = p.pair_prefill_ms_per_ktok > 0 ? p.pair_prefill_ms_per_ktok : local_prefill;
    const auto worker_prefill_rate = [&](std::size_t r) -> double {
        if (r < d.worker_prefill_ms_per_ktok.size() && d.worker_prefill_ms_per_ktok[r] > 0.0)
            return d.worker_prefill_ms_per_ktok[r];
        return local_prefill;
    };
    const auto maybe_ring_prefill = [&]() -> bool {
        if (!ring_eligible) return false;
        if (!(d.prompt_tokens > 0.0) || !std::isfinite(d.prompt_tokens)) return false;
        if (!std::isfinite(d.ring_peer_opportunity_ms)) return false;
        const double dynamic_opp_ms = std::max(0.0, d.ring_peer_opportunity_ms);
        if (!has_ring_table) {
            const double local_prefill_ms = local_prefill * d.prompt_tokens / 1000.0;
            const double ring_prefill_ms = (d.pair_active ? 0.0 : p.pair_setup_ms) + d.prefix_saved_ms +
                pair_prefill * d.prompt_tokens / 1000.0 + p.ring_peer_opportunity_ms + dynamic_opp_ms;
            if (ring_prefill_ms * (1.0 + p.min_gain) < local_prefill_ms) {
                result.ring_ms = ring_prefill_ms;
                return true;
            }
            return false;
        }
        const std::uint64_t ring_pool_mask = d.lockstep_eligible_mask
            ? (d.lockstep_eligible_mask & active_mask)
            : active_mask;
        const std::uint32_t ring_pool_count = static_cast<std::uint32_t>(std::popcount(ring_pool_mask));
        if (ring_pool_count < 2U) return false;

        double best_local_rate = local_prefill;
        if (!d.worker_prefill_ms_per_ktok.empty() && !local_ranks.empty()) {
            best_local_rate = std::numeric_limits<double>::infinity();
            for (const std::size_t r : local_ranks) {
                best_local_rate = std::min(best_local_rate, worker_prefill_rate(r));
            }
            if (!std::isfinite(best_local_rate) || !(best_local_rate > 0.0)) best_local_rate = local_prefill;
        }
        const double local_prefill_ms = best_local_rate * d.prompt_tokens / 1000.0;
        if (!(local_prefill_ms > 0.0)) return false;

        const double ref_prefill = p.prefill_ms_per_ktok > 0.0 ? p.prefill_ms_per_ktok : best_local_rate;
        std::vector<double> pool_rates;
        pool_rates.reserve(ring_pool_count);
        for (std::size_t r = 0; r < n; ++r) {
            if ((ring_pool_mask >> r) & 1U) pool_rates.push_back(worker_prefill_rate(r));
        }
        std::sort(pool_rates.begin(), pool_rates.end());

        struct RingSeriesKey {
            std::uint32_t world = 0;
            std::uint32_t width = 0;
            std::uint64_t member_mask = 0;
            bool operator==(const RingSeriesKey&) const = default;
        };
        std::vector<RingSeriesKey> seen_keys;
        seen_keys.reserve(p.curve.ring_curves.size());

        bool found = false;
        double best_total_ms = 0.0;
        std::uint32_t best_world = 0, best_windows = 0, best_width = 0;

        for (const auto& seed : p.curve.ring_curves) {
            const RingSeriesKey key{seed.world, seed.width, seed.member_mask};
            if (std::find(seen_keys.begin(), seen_keys.end(), key) != seen_keys.end()) continue;
            seen_keys.push_back(key);

            if (key.world < 2U || key.width == 0U) continue;
            if (key.member_mask != 0U) {
                if ((key.member_mask & ring_pool_mask) != key.member_mask) continue;
                if (d.lockstep_eligible_mask != 0U && key.member_mask != ring_pool_mask) continue;
            } else {
                if (key.world > ring_pool_count || key.world > pool_rates.size()) continue;
                if (d.lockstep_eligible_mask != 0U && key.world != ring_pool_count) continue;
            }

            const double windows_d = std::ceil(d.prompt_tokens / static_cast<double>(key.width));
            if (!(windows_d >= 2.0) || windows_d > static_cast<double>(std::numeric_limits<std::uint32_t>::max()))
                continue;
            const std::uint64_t k_windows = static_cast<std::uint64_t>(windows_d);

            // Look up exact (N, K, W) measurement, or bracket/scale in ceil(K / N) rounds-space so
            // odd-window imbalance ceil(K / N) is always charged faithfully.
            bool exact_found = false;
            double exact_ms = 0.0;
            std::uint32_t k_lo = 0, k_hi = 0;
            double ms_lo = 0.0, ms_hi = 0.0;
            for (const auto& entry : p.curve.ring_curves) {
                if (entry.world != key.world || entry.width != key.width || entry.member_mask != key.member_mask)
                    continue;
                if (entry.windows == k_windows) {
                    if (!exact_found || entry.ring_ms < exact_ms) {
                        exact_found = true;
                        exact_ms = entry.ring_ms;
                    }
                } else if (entry.windows < k_windows) {
                    if (entry.windows > k_lo) {
                        k_lo = entry.windows;
                        ms_lo = entry.ring_ms;
                    }
                } else {
                    if (k_hi == 0U || entry.windows < k_hi) {
                        k_hi = entry.windows;
                        ms_hi = entry.ring_ms;
                    }
                }
            }

            const auto rounds_of = [&](std::uint64_t k) -> std::uint64_t {
                return (k + key.world - 1U) / key.world;
            };
            double base_ring_ms = 0.0;
            if (exact_found) {
                base_ring_ms = exact_ms;
            } else if (k_lo == 0U) {
                continue; // never extrapolate below the smallest measured K
            } else if (k_hi != 0U) {
                const std::uint64_t r_lo = rounds_of(k_lo);
                const std::uint64_t r_hi = rounds_of(k_hi);
                const std::uint64_t r_k = rounds_of(k_windows);
                const double t = (r_hi > r_lo)
                    ? (static_cast<double>(r_k - r_lo) / static_cast<double>(r_hi - r_lo))
                    : (static_cast<double>(k_windows - k_lo) / static_cast<double>(k_hi - k_lo));
                base_ring_ms = ms_lo + t * (ms_hi - ms_lo);
            } else {
                const std::uint64_t r_lo = rounds_of(k_lo);
                const std::uint64_t r_k = rounds_of(k_windows);
                base_ring_ms = ms_lo * (static_cast<double>(r_k) / static_cast<double>(r_lo));
            }
            if (!(base_ring_ms > 0.0)) continue;

            // Slowest participating rank paces the ring pipeline.
            double slowest_rate = ref_prefill;
            if (!d.worker_prefill_ms_per_ktok.empty()) {
                if (key.member_mask != 0U) {
                    slowest_rate = 0.0;
                    for (std::size_t r = 0; r < n; ++r) {
                        if ((key.member_mask >> r) & 1U) {
                            slowest_rate = std::max(slowest_rate, worker_prefill_rate(r));
                        }
                    }
                } else {
                    slowest_rate = pool_rates[static_cast<std::size_t>(key.world - 1U)];
                }
            }
            const double slowest_factor = ref_prefill > 0.0 ? std::max(1.0, slowest_rate / ref_prefill) : 1.0;
            const double paced_ring_ms = base_ring_ms * slowest_factor;
            const double opportunity_ms =
                static_cast<double>(key.world - 1U) * p.ring_peer_opportunity_ms + dynamic_opp_ms;
            const double total_ring_ms = (d.pair_active ? 0.0 : p.pair_setup_ms) + d.prefix_saved_ms +
                paced_ring_ms + opportunity_ms;

            if (total_ring_ms * (1.0 + p.min_gain) < local_prefill_ms) {
                const bool better = !found || total_ring_ms < best_total_ms ||
                    (total_ring_ms == best_total_ms && (key.world < best_world ||
                     (key.world == best_world && key.width > best_width)));
                if (better) {
                    found = true;
                    best_total_ms = total_ring_ms;
                    best_world = key.world;
                    best_windows = static_cast<std::uint32_t>(k_windows);
                    best_width = key.width;
                }
            }
        }
        if (!found) return false;
        result.ring_world = best_world;
        result.ring_windows = best_windows;
        result.ring_width = best_width;
        result.ring_ms = best_total_ms;
        return true;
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
    if (ramp_rejected && !best_clique_curve) return decide(independent, "unqualified_ramp");
    if (result.dp_tokens_s <= 0 || result.pair_ms <= 0 || fastest_unbounded <= 0 || !best_clique_curve) {
        if (has_ring_table && maybe_ring_prefill()) {
            result.prefill_ring = true;
            return decide(independent, "ring_prefill_dp_decode");
        }
        return decide(independent, "unpriced_width");
    }
    // A burst may reach the backend one admission at a time. Never use a
    // projected win to cross a missing or losing single-worker price.
    if (!ramp_ok(*best_clique_curve)) return decide(independent, "unqualified_ramp");
    if (d.prompt_tokens >= p.long_prefill_tokens && p.pair_prefill_ms_per_ktok <= 0) {
        if (maybe_ring_prefill()) {
            result.prefill_ring = true;
            return decide(independent, "ring_prefill_dp_decode");
        }
        return decide(independent, "unpriced_long_prefill");
    }

    // Odd DP cohorts progress asynchronously. Compare against both their
    // aggregate rate and their slowest user, and against a single full cohort.
    const double independent_ms = std::min(result.dp_worst_ms, 1000 * width / result.dp_tokens_s);
    const double target = single_fits ? std::min(single_ms, independent_ms) : independent_ms;
    const double arrivals = static_cast<double>(priced - d.requests + 1);
    const double indep_workers = static_cast<double>(std::max<std::size_t>(local_ranks.size(), 2U));
    // Charge a serial prompt per arrival on the TP clique. Independent
    // workers can run their equal-sized prompts concurrently across N workers.
    const double prefill_delta = (arrivals * pair_prefill - std::ceil(arrivals / indep_workers) * local_prefill) *
        d.prompt_tokens / 1000;
    const double switch_ms = (d.pair_active ? 0 : p.pair_setup_ms) + d.prefix_saved_ms + prefill_delta;
    const double price = result.pair_ms + switch_ms / std::max(1.0, d.output_tokens);
    // Prefill savings cannot qualify a losing decode partition. When opted in,
    // allow advisory decoupled window_ring prefill with independent decode if
    // the peer is idle and ring prefill wins after setup and prefix costs.
    const bool decode_loses = (single_fits && result.pair_ms >= single_ms) ||
        result.pair_ms > target * (1 + p.min_gain);
    if (decode_loses) {
        if (maybe_ring_prefill()) {
            result.prefill_ring = true;
            return decide(independent, "ring_prefill_dp_decode");
        }
        if (single_fits && result.pair_ms >= single_ms) return decide(independent, "one_worker_faster");
        return decide(independent, "independent_gain");
    }
    const auto choose_tp = [&](std::string_view reason) {
        result.tp_mask = best_clique_mask;
        result.tp_size = static_cast<std::uint32_t>(std::popcount(best_clique_mask));
        return decide(Mode::lockstep_pair, reason);
    };
    if (price * (1 + p.min_gain) < target)
        return choose_tp(priced > d.requests ? "batch_gain" : "pair_gain");
    if (price <= target * (1 + p.min_gain)) {
        if (!d.pair_active && maybe_ring_prefill()) {
            result.prefill_ring = true;
            return decide(independent, "ring_prefill_dp_decode");
        }
        result.held = true;
        return d.pair_active ? choose_tp("deadband") : decide(independent, "deadband");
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
    if (last.prefill_ring) {
        last_obj.emplace_back("prefill_ring", true);
        if (last.ring_width > 0U) {
            last_obj.emplace_back("ring_world", std::uint64_t{last.ring_world});
            last_obj.emplace_back("ring_windows", std::uint64_t{last.ring_windows});
            last_obj.emplace_back("ring_width", std::uint64_t{last.ring_width});
            last_obj.emplace_back("ring_ms", last.ring_ms);
        }
    }
    if (last.tp_mask) {
        last_obj.emplace_back("tp_mask", last.tp_mask);
        last_obj.emplace_back("tp_size", std::uint64_t{last.tp_size});
    }
    if (last.decode_mask) last_obj.emplace_back("decode_mask", last.decode_mask);
    if (last.prefill_mask) last_obj.emplace_back("prefill_mask", last.prefill_mask);
    return Json::Object{{"decisions", totals}, {"changes", changes}, {"held", held},
        {"prefill_deferral_attempts", prefill_deferrals}, {"last", std::move(last_obj)}};
}

} // namespace strix::serve
