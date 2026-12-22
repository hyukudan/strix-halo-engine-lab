#include "strix/cli/launch_planner.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace strix::cli {
namespace {

constexpr std::uint16_t kDefaultWorkerPort = 8080;
constexpr std::uint16_t kDefaultRouterPort = 8090;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

std::uint64_t sat_add(std::uint64_t a, std::uint64_t b) noexcept {
    return (UINT64_MAX - a < b) ? UINT64_MAX : (a + b);
}

std::string format_gib(std::uint64_t bytes) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(1) << (static_cast<double>(bytes) / kGiB) << " GiB";
    return os.str();
}

std::string make_api_url(const std::string& host, std::uint16_t port) {
    const std::string effective_host = host.empty() ? std::string("127.0.0.1") : host;
    if (effective_host.find(':') != std::string::npos && !effective_host.starts_with('[')) {
        return "http://[" + effective_host + "]:" + std::to_string(port);
    }
    return "http://" + effective_host + ":" + std::to_string(port);
}

std::uint64_t scale_kv_bytes(const ModelMemoryEstimate& mem, std::uint32_t context) noexcept {
    if (mem.kv_baseline_context == 0 || context == 0 || context == mem.kv_baseline_context) {
        return mem.kv_per_slot_bytes;
    }
    const long double scaled =
        static_cast<long double>(mem.kv_per_slot_bytes) *
        (static_cast<long double>(context) / static_cast<long double>(mem.kv_baseline_context));
    if (!std::isfinite(scaled) || scaled < 0.0L) return mem.kv_per_slot_bytes;
    return static_cast<std::uint64_t>(std::ceil(scaled));
}

std::uint64_t ceil_div(std::uint64_t a, std::uint64_t d) noexcept {
    if (a == 0 || d == 0) return 0;
    return (a - 1) / d + 1;
}

bool has_link(const LinkSummary& link) noexcept {
    return !link.transport.empty() && link.transport != "none";
}

std::uint64_t mul_sat(std::uint64_t a, std::uint64_t b) noexcept {
    if (a == 0 || b == 0) return 0;
    return (UINT64_MAX / a < b) ? UINT64_MAX : (a * b);
}

std::string format_link_line(const LinkSummary& link) {
    std::ostringstream os;
    const std::string transport = link.transport.empty() ? std::string("none") : link.transport;
    os << transport;
    if (link.streams > 0) {
        os << ", " << link.streams << (link.streams == 1 ? " stream" : " streams");
    }
    if (transport != "none") {
        os << ", " << (link.measured ? "measured" : "unmeasured");
        if (link.bandwidth_gbps > 0.0) {
            os << " (" << std::fixed << std::setprecision(1) << link.bandwidth_gbps << " Gbps)";
        }
        os << "; RX errors " << (link.rx_errors_ok ? "OK" : "CHECK");
        os << "; gpu_poll " << (link.gpu_poll_off ? "off (advisory)" : "on (advisory)");
        if (transport == "tcp") {
            os << "; slow link";
        }
    }
    if (!link.note.empty()) {
        os << "; " << link.note;
    }
    return os.str();
}

std::optional<std::pair<std::size_t, std::size_t>> find_identity_mismatch(
    const std::vector<DetectedNode>& nodes,
    bool require_present = true) {
    if (nodes.size() < 2) return std::nullopt;
    const std::string& first = nodes[0].execution_identity;
    if (require_present && first.empty()) {
        return std::make_pair(std::size_t{0}, std::size_t{1});
    }
    for (std::size_t i = 1; i < nodes.size(); ++i) {
        const std::string& cur = nodes[i].execution_identity;
        if (require_present) {
            if (cur.empty() || first != cur) {
                return std::make_pair(std::size_t{0}, i);
            }
        } else if (!first.empty() && !cur.empty() && first != cur) {
            return std::make_pair(std::size_t{0}, i);
        } else if (first.empty() != cur.empty()) {
            return std::make_pair(std::size_t{0}, i);
        }
    }
    return std::nullopt;
}

// Finds the best 2-node pair (highest combined free memory) that both fit `required_per_node`
// and share the same non-empty execution_identity.
std::optional<std::pair<std::size_t, std::size_t>> select_split_pair(
    const std::vector<DetectedNode>& nodes,
    std::uint64_t required_per_node) {
    std::optional<std::pair<std::size_t, std::size_t>> best;
    std::uint64_t best_free_sum = 0;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].execution_identity.empty() || nodes[i].free_bytes < required_per_node) continue;
        for (std::size_t j = i + 1; j < nodes.size(); ++j) {
            if (nodes[j].execution_identity != nodes[i].execution_identity) continue;
            if (nodes[j].free_bytes < required_per_node) continue;
            const std::uint64_t free_sum = sat_add(nodes[i].free_bytes, nodes[j].free_bytes);
            if (!best.has_value() || free_sum > best_free_sum) {
                best = std::make_pair(i, j);
                best_free_sum = free_sum;
            }
        }
    }
    return best;
}

std::string identity_display(const std::string& id) {
    return id.empty() ? std::string("<missing>") : id;
}

std::string mode_banner_text(LaunchMode mode, std::size_t active_nodes) {
    switch (mode) {
    case LaunchMode::single: return "single node";
    case LaunchMode::replica:
        return "replica across " + std::to_string(active_nodes) + (active_nodes == 1 ? " node" : " nodes");
    case LaunchMode::split:
        return "split across " + std::to_string(active_nodes) + (active_nodes == 1 ? " node" : " nodes");
    case LaunchMode::refuse_does_not_fit:
        return "refused";
    }
    return "refused";
}

serve::Json link_to_json(const LinkSummary& link) {
    serve::Json obj = serve::Json::object();
    obj.set("transport", link.transport.empty() ? std::string("none") : link.transport);
    obj.set("streams", static_cast<std::uint64_t>(link.streams));
    obj.set("measured", link.measured);
    obj.set("bandwidth_gbps", link.bandwidth_gbps);
    obj.set("rx_errors_ok", link.rx_errors_ok);
    obj.set("gpu_poll_off", link.gpu_poll_off);
    obj.set("summary", format_link_line(link));
    if (!link.note.empty()) obj.set("note", link.note);
    return obj;
}

std::uint64_t compute_whole_required(const ModelMemoryEstimate& mem,
                                     std::uint32_t context,
                                     std::uint32_t slots,
                                     bool drafter) noexcept {
    const std::uint64_t kv_total = mul_sat(scale_kv_bytes(mem, context), static_cast<std::uint64_t>(slots));
    std::uint64_t total = mem.weights_bytes;
    total = sat_add(total, kv_total);
    total = sat_add(total, mem.workspace_bytes);
    total = sat_add(total, mem.staging_bytes);
    total = sat_add(total, mem.safety_margin_bytes);
    if (drafter) total = sat_add(total, mem.drafter_bytes);
    return total;
}

std::uint64_t compute_split_required_per_node(const ModelMemoryEstimate& mem,
                                              std::uint32_t context,
                                              std::uint32_t slots,
                                              bool drafter) noexcept {
    // Split is capped to a 2-node pair.
    constexpr std::uint64_t kSplitRanks = 2;
    const std::uint64_t weights = mem.split_rank_weights_bytes > 0
        ? mem.split_rank_weights_bytes
        : ceil_div(mem.weights_bytes, kSplitRanks);
    const std::uint64_t kv_total = mul_sat(scale_kv_bytes(mem, context), static_cast<std::uint64_t>(slots));
    const std::uint64_t kv_share = ceil_div(kv_total, kSplitRanks);
    std::uint64_t overhead = 0;
    if (mem.split_rank_overhead_bytes > 0) {
        // Explicit split overhead still charges context/slots KV share to prevent OOM admission.
        overhead = sat_add(mem.split_rank_overhead_bytes, kv_share);
    } else {
        overhead = sat_add(kv_share, mem.workspace_bytes);
        overhead = sat_add(overhead, mem.staging_bytes);
        overhead = sat_add(overhead, mem.safety_margin_bytes);
    }
    std::uint64_t total = sat_add(weights, overhead);
    if (drafter) total = sat_add(total, mem.drafter_bytes);
    return total;
}

NodePlanEntry make_node_entry(const DetectedNode& node, NodeRole role, std::uint64_t required) {
    NodePlanEntry entry;
    entry.id = node.id;
    entry.label = node.label;
    entry.role = role;
    entry.total_bytes = node.total_bytes;
    entry.free_bytes = node.free_bytes;
    entry.required_bytes = required;
    entry.is_uma = node.is_uma;
    entry.execution_identity = node.execution_identity;
    entry.fits = node.free_bytes >= required;
    entry.margin_bytes = entry.fits ? (node.free_bytes - required) : 0;
    return entry;
}

} // namespace

std::string_view to_string(LaunchProfile profile) noexcept {
    switch (profile) {
    case LaunchProfile::exact: return "exact";
    case LaunchProfile::fast: return "fast";
    case LaunchProfile::turbo: return "turbo";
    }
    return "exact";
}

std::string_view to_string(LaunchMode mode) noexcept {
    switch (mode) {
    case LaunchMode::single: return "single";
    case LaunchMode::replica: return "replica";
    case LaunchMode::split: return "split";
    case LaunchMode::refuse_does_not_fit: return "refuse_does_not_fit";
    }
    return "refuse_does_not_fit";
}

std::string_view to_string(PairModeOverride mode) noexcept {
    switch (mode) {
    case PairModeOverride::auto_mode: return "auto";
    case PairModeOverride::single: return "single";
    case PairModeOverride::replica: return "replica";
    case PairModeOverride::split: return "split";
    }
    return "auto";
}

std::string_view to_string(NodeRole role) noexcept {
    switch (role) {
    case NodeRole::single: return "single";
    case NodeRole::replica: return "replica";
    case NodeRole::split: return "split";
    case NodeRole::idle: return "idle";
    case NodeRole::refused: return "refused";
    }
    return "idle";
}

std::optional<LaunchProfile> parse_launch_profile(std::string_view text) noexcept {
    if (text == "exact") return LaunchProfile::exact;
    if (text == "fast") return LaunchProfile::fast;
    if (text == "turbo") return LaunchProfile::turbo;
    return std::nullopt;
}

std::optional<PairModeOverride> parse_pair_mode_override(std::string_view text) noexcept {
    if (text == "auto") return PairModeOverride::auto_mode;
    if (text == "single") return PairModeOverride::single;
    if (text == "replica") return PairModeOverride::replica;
    if (text == "split") return PairModeOverride::split;
    return std::nullopt;
}

std::string LaunchPlan::format_startup_banner() const {
    std::size_t active_nodes = 0;
    for (const auto& n : nodes) {
        if (n.role == NodeRole::single || n.role == NodeRole::replica || n.role == NodeRole::split) {
            ++active_nodes;
        }
    }
    std::ostringstream os;
    os << "Model    " << model_name << "    profile " << to_string(profile) << '\n';
    os << "Plan     " << mode_banner_text(mode, active_nodes)
       << "   reason: " << reason << '\n';
    if (mode == LaunchMode::split || mode == LaunchMode::replica || link.transport != "none") {
        os << "Link     " << format_link_line(link) << '\n';
    }
    os << "Drafter  " << (drafter ? "on" : "off")
       << "                     disk tier " << (disk_tier ? "on" : "off") << '\n';
    os << "API      " << api_url << '\n';
    return os.str();
}

std::string LaunchPlan::format_explain() const {
    std::ostringstream os;
    os << "Launch plan explanation\n";
    os << "  model:          " << model_name << '\n';
    os << "  mode:           " << to_string(mode) << '\n';
    os << "  admitted:       " << (admitted() ? "yes" : "no") << '\n';
    if (!refusal_code.empty()) {
        os << "  refusal_code:   " << refusal_code << '\n';
    }
    os << "  reason:         " << reason << '\n';
    os << "  profile:        " << to_string(profile) << '\n';
    os << "  context:        " << context << '\n';
    os << "  slots:          " << slots << '\n';
    os << "  drafter:        " << (drafter ? "on" : "off") << '\n';
    os << "  disk_tier:      " << (disk_tier ? "on" : "off") << '\n';
    os << "  api_url:        " << api_url << '\n';
    os << "  whole_required: " << format_gib(whole_required_bytes)
       << " (" << whole_required_bytes << " bytes)\n";
    os << "  split_per_node: " << format_gib(split_required_per_node_bytes)
       << " (" << split_required_per_node_bytes << " bytes)\n";
    os << "  link:           " << format_link_line(link) << '\n';
    os << "  nodes (" << nodes.size() << "):\n";
    for (const auto& n : nodes) {
        os << "    - " << (n.id.empty() ? "<unnamed>" : n.id)
           << " role=" << to_string(n.role)
           << " type=" << (n.is_uma ? "UMA" : "VRAM")
           << " free=" << format_gib(n.free_bytes)
           << " required=" << format_gib(n.required_bytes)
           << " fits=" << (n.fits ? "true" : "false")
           << " margin=" << format_gib(n.margin_bytes)
           << " identity=" << identity_display(n.execution_identity) << '\n';
    }
    return os.str();
}

serve::Json LaunchPlan::to_json() const {
    serve::Json obj = serve::Json::object();
    obj.set("schema", "strix-launch-plan/v1");
    obj.set("model", model_name);
    obj.set("mode", std::string(to_string(mode)));
    obj.set("admitted", admitted());
    obj.set("profile", std::string(to_string(profile)));
    obj.set("context", static_cast<std::uint64_t>(context));
    obj.set("slots", static_cast<std::uint64_t>(slots));
    obj.set("drafter", drafter);
    obj.set("disk_tier", disk_tier);
    obj.set("api_url", api_url);
    obj.set("reason", reason);
    if (!refusal_code.empty()) obj.set("refusal_code", refusal_code);
    obj.set("whole_required_bytes", whole_required_bytes);
    obj.set("split_required_per_node_bytes", split_required_per_node_bytes);
    obj.set("link", link_to_json(link));

    serve::Json nodes_arr = serve::Json::array();
    for (const auto& n : nodes) {
        serve::Json nj = serve::Json::object();
        nj.set("id", n.id);
        if (!n.label.empty()) nj.set("label", n.label);
        nj.set("role", std::string(to_string(n.role)));
        nj.set("is_uma", n.is_uma);
        nj.set("total_bytes", n.total_bytes);
        nj.set("free_bytes", n.free_bytes);
        nj.set("required_bytes", n.required_bytes);
        nj.set("margin_bytes", n.margin_bytes);
        nj.set("fits", n.fits);
        nj.set("execution_identity", n.execution_identity);
        nodes_arr.push(std::move(nj));
    }
    obj.set("nodes", std::move(nodes_arr));
    obj.set("banner", format_startup_banner());
    obj.set("explain", format_explain());
    return obj;
}

LaunchPlan build_launch_plan(const LaunchPlanInput& input) {
    LaunchPlan plan;
    // Safety invariant: never silently switch models.
    plan.model_name = input.model_name;
    plan.profile = input.overrides.profile.value_or(LaunchProfile::exact);
    plan.context = input.overrides.context > 0 ? input.overrides.context : input.memory.default_context;
    plan.slots = input.overrides.slots > 0 ? input.overrides.slots : std::max<std::uint32_t>(1, input.memory.default_slots);
    plan.drafter = input.overrides.drafter.value_or(input.memory.supports_drafter);
    plan.disk_tier = input.overrides.disk_tier.value_or(false);
    plan.link = input.link;

    const std::uint16_t worker_port = input.overrides.api_port ? input.overrides.api_port : kDefaultWorkerPort;
    const std::uint16_t router_port = input.overrides.api_port ? input.overrides.api_port : kDefaultRouterPort;
    plan.api_url = make_api_url(input.overrides.api_host, worker_port);

    plan.whole_required_bytes = compute_whole_required(input.memory, plan.context, plan.slots, plan.drafter);
    plan.split_required_per_node_bytes = compute_split_required_per_node(
        input.memory, plan.context, plan.slots, plan.drafter);

    auto refuse = [&](std::string code, std::string reason, std::uint64_t required_for_nodes) {
        plan.mode = LaunchMode::refuse_does_not_fit;
        plan.refusal_code = std::move(code);
        plan.reason = std::move(reason);
        plan.api_url = make_api_url(input.overrides.api_host, worker_port);
        plan.nodes.clear();
        for (const auto& n : input.nodes) {
            plan.nodes.push_back(make_node_entry(n, NodeRole::refused, required_for_nodes));
        }
        return plan;
    };

    if (input.overrides.drafter.has_value() && *input.overrides.drafter && !input.memory.supports_drafter) {
        return refuse("unsupported_option",
                      "drafter requested, but model does not support drafter",
                      plan.whole_required_bytes);
    }
    if (input.overrides.disk_tier.has_value() && *input.overrides.disk_tier && !input.memory.supports_disk_tier) {
        return refuse("unsupported_option",
                      "disk tier requested, but model does not support disk tier",
                      plan.whole_required_bytes);
    }
    plan.disk_tier = plan.disk_tier && input.memory.supports_disk_tier;

    if (input.nodes.empty()) {
        return refuse("no_devices", "no compatible devices detected", plan.whole_required_bytes);
    }

    const PairModeOverride requested = input.overrides.pair_mode;
    const bool explicit_pair_pool = input.overrides.pair_requested ||
                                    requested == PairModeOverride::replica ||
                                    requested == PairModeOverride::split;

    // Safety invariant: EVERY multi-node plan (replica or split) requires non-empty matching execution_identity.
    const auto identity_mismatch = find_identity_mismatch(input.nodes, /*require_present=*/true);
    if (input.nodes.size() >= 2 && identity_mismatch.has_value() && explicit_pair_pool) {
        const auto [i, j] = *identity_mismatch;
        return refuse(
            "identity_mismatch",
            "cannot form multi-node pool without matching non-empty execution_identity (" +
                input.nodes[i].id + "=" + identity_display(input.nodes[i].execution_identity) + ", " +
                input.nodes[j].id + "=" + identity_display(input.nodes[j].execution_identity) + ")",
            plan.whole_required_bytes);
    }

    std::size_t whole_fit_count = 0;
    std::size_t first_whole_fit = 0;
    for (std::size_t i = 0; i < input.nodes.size(); ++i) {
        if (input.nodes[i].free_bytes >= plan.whole_required_bytes) {
            if (whole_fit_count == 0) first_whole_fit = i;
            ++whole_fit_count;
        }
    }

    const bool has_identity_mismatch = identity_mismatch.has_value();
    const auto split_pair = input.memory.supports_split
        ? select_split_pair(input.nodes, plan.split_required_per_node_bytes)
        : std::nullopt;

    auto apply_single = [&](std::size_t idx, std::string reason) {
        plan.mode = LaunchMode::single;
        plan.api_url = make_api_url(input.overrides.api_host, worker_port);
        plan.reason = std::move(reason);
        plan.nodes.clear();
        for (std::size_t i = 0; i < input.nodes.size(); ++i) {
            plan.nodes.push_back(make_node_entry(
                input.nodes[i],
                i == idx ? NodeRole::single : NodeRole::idle,
                i == idx ? plan.whole_required_bytes : 0));
        }
        return plan;
    };

    auto apply_replica = [&](std::string reason) {
        plan.mode = LaunchMode::replica;
        plan.api_url = make_api_url(input.overrides.api_host, router_port);
        plan.reason = std::move(reason);
        plan.nodes.clear();
        for (const auto& n : input.nodes) {
            const bool fits = n.free_bytes >= plan.whole_required_bytes;
            plan.nodes.push_back(make_node_entry(
                n, fits ? NodeRole::replica : NodeRole::idle, fits ? plan.whole_required_bytes : 0));
        }
        return plan;
    };

    auto apply_split = [&](std::pair<std::size_t, std::size_t> pair_idx, std::string reason) {
        plan.mode = LaunchMode::split;
        plan.api_url = make_api_url(input.overrides.api_host, worker_port);
        if (input.link.transport == "tcp") {
            reason += "; slow link (tcp)";
        }
        plan.reason = std::move(reason);
        plan.nodes.clear();
        for (std::size_t i = 0; i < input.nodes.size(); ++i) {
            const bool selected = (i == pair_idx.first || i == pair_idx.second);
            plan.nodes.push_back(make_node_entry(
                input.nodes[i],
                selected ? NodeRole::split : NodeRole::idle,
                selected ? plan.split_required_per_node_bytes : 0));
        }
        return plan;
    };

    if (requested == PairModeOverride::single) {
        if (whole_fit_count > 0) {
            return apply_single(first_whole_fit, "fits on one node (requested single)");
        }
        return refuse("does_not_fit",
                      "model requires " + format_gib(plan.whole_required_bytes) +
                          " and does not fit on any single node",
                      plan.whole_required_bytes);
    }

    if (requested == PairModeOverride::replica) {
        if (input.nodes.size() < 2) {
            if (whole_fit_count == 1) {
                return apply_single(0, "fits on one node; only one node detected");
            }
            return refuse("does_not_fit",
                          "replica mode requires at least one node with " + format_gib(plan.whole_required_bytes),
                          plan.whole_required_bytes);
        }
        if (whole_fit_count >= 2) {
            return apply_replica("whole model fits on " + std::to_string(whole_fit_count) + " nodes");
        }
        if (whole_fit_count == 1) {
            return apply_replica("whole model fits on 1 of " + std::to_string(input.nodes.size()) +
                                 " nodes; other nodes idle");
        }
        return refuse("does_not_fit",
                      "replica mode requested, but whole model (" + format_gib(plan.whole_required_bytes) +
                          ") fits on no node",
                      plan.whole_required_bytes);
    }

    if (requested == PairModeOverride::split) {
        if (input.nodes.size() < 2) {
            return refuse("does_not_fit",
                          "split mode requires at least 2 nodes",
                          plan.split_required_per_node_bytes);
        }
        if (!input.memory.supports_split) {
            return refuse("split_unsupported",
                          "model does not support split execution",
                          plan.whole_required_bytes);
        }
        if (!has_link(input.link)) {
            return refuse("no_link",
                          "split mode requires a measured or configured link (transport is none)",
                          plan.split_required_per_node_bytes);
        }
        if (split_pair.has_value()) {
            const std::string suffix = input.nodes.size() > 2
                ? " (selected 2 of " + std::to_string(input.nodes.size()) + " nodes; split is capped to 2)"
                : "";
            return apply_split(*split_pair, "requested split across 2 nodes" + suffix);
        }
        return refuse("does_not_fit",
                      "split route requires " + format_gib(plan.split_required_per_node_bytes) +
                          " per node and does not fit across any eligible 2-node pair",
                      plan.split_required_per_node_bytes);
    }

    // auto mode:
    if (input.nodes.size() == 1) {
        if (whole_fit_count == 1) {
            return apply_single(0, "fits on one node");
        }
        return refuse("does_not_fit",
                      "model requires " + format_gib(plan.whole_required_bytes) +
                          " but node has " + format_gib(input.nodes[0].free_bytes) + " free",
                      plan.whole_required_bytes);
    }

    // Multiple nodes in auto mode.
    if (has_identity_mismatch) {
        if (whole_fit_count > 0) {
            return apply_single(first_whole_fit,
                                "fits on one node; skipping multi-node pool due to missing or mismatched execution_identity");
        }
        const auto [i, j] = *identity_mismatch;
        return refuse(
            "identity_mismatch",
            "does not fit on one node and cannot split without matching non-empty execution_identity (" +
                input.nodes[i].id + "=" + identity_display(input.nodes[i].execution_identity) + ", " +
                input.nodes[j].id + "=" + identity_display(input.nodes[j].execution_identity) + ")",
            plan.whole_required_bytes);
    }

    if (whole_fit_count >= 2) {
        return apply_replica("whole model fits on " + std::to_string(whole_fit_count) + " nodes");
    }
    if (whole_fit_count == 1) {
        return apply_single(first_whole_fit,
                            "fits on one node (" + input.nodes[first_whole_fit].id + "); other nodes idle");
    }
    if (split_pair.has_value()) {
        if (!has_link(input.link)) {
            return refuse("no_link",
                          "does not fit on one node and no inter-node link is available for split (transport is none)",
                          plan.split_required_per_node_bytes);
        }
        std::string reason = "does not fit on one node";
        if (input.nodes.size() > 2) {
            reason += " (selected 2 of " + std::to_string(input.nodes.size()) + " nodes; split is capped to 2)";
        }
        return apply_split(*split_pair, std::move(reason));
    }
    if (!input.memory.supports_split) {
        return refuse("does_not_fit",
                      "whole model (" + format_gib(plan.whole_required_bytes) +
                          ") fits on no node and model has no split route",
                      plan.whole_required_bytes);
    }
    return refuse("does_not_fit",
                  "model does not fit on one node (" + format_gib(plan.whole_required_bytes) +
                      ") or split (" + format_gib(plan.split_required_per_node_bytes) + " per node)",
                  plan.split_required_per_node_bytes);
}

} // namespace strix::cli
