#pragma once

#include "strix/serve/json.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace strix::cli {

enum class LaunchProfile : std::uint8_t { exact, fast, turbo };
enum class LaunchMode : std::uint8_t { single, replica, split, refuse_does_not_fit };
enum class PairModeOverride : std::uint8_t { auto_mode, single, replica, split };
enum class NodeRole : std::uint8_t { single, replica, split, idle, refused };

[[nodiscard]] std::string_view to_string(LaunchProfile profile) noexcept;
[[nodiscard]] std::string_view to_string(LaunchMode mode) noexcept;
[[nodiscard]] std::string_view to_string(PairModeOverride mode) noexcept;
[[nodiscard]] std::string_view to_string(NodeRole role) noexcept;

[[nodiscard]] std::optional<LaunchProfile> parse_launch_profile(std::string_view text) noexcept;
[[nodiscard]] std::optional<PairModeOverride> parse_pair_mode_override(std::string_view text) noexcept;

struct ModelMemoryEstimate {
    std::uint64_t weights_bytes = 0;
    std::uint64_t kv_per_slot_bytes = 0;
    std::uint64_t drafter_bytes = 0;
    std::uint64_t workspace_bytes = 0;
    std::uint64_t staging_bytes = 0;
    std::uint64_t safety_margin_bytes = 0;
    // Optional explicit split-route per-rank costs. When zero, the planner derives a
    // symmetric 2-way split estimate from the whole-model footprint.
    std::uint64_t split_rank_weights_bytes = 0;
    std::uint64_t split_rank_overhead_bytes = 0;
    bool supports_split = true;
    bool supports_drafter = false;
    bool supports_disk_tier = false;
    std::uint32_t default_context = 8192;
    std::uint32_t default_slots = 1;
    // When non-zero, kv_per_slot_bytes is scaled linearly relative to this baseline context.
    std::uint32_t kv_baseline_context = 0;
};

struct DetectedNode {
    std::string id;
    std::string label;
    std::uint64_t total_bytes = 0;
    std::uint64_t free_bytes = 0; // Free VRAM or UMA budget.
    bool is_uma = false;
    std::string execution_identity;
    std::uint64_t disk_tier_free_bytes = 0;
};

struct LinkSummary {
    std::string transport = "none"; // e.g. "usb4", "rdma", "tcp", "none"
    std::uint32_t streams = 0;
    bool measured = false;
    double bandwidth_gbps = 0.0;
    bool rx_errors_ok = true;
    bool gpu_poll_off = true;
    std::string note;
};

struct LaunchOverrides {
    std::optional<LaunchProfile> profile;
    std::uint32_t context = 0;
    std::uint32_t slots = 0;
    std::optional<bool> drafter;
    std::optional<bool> disk_tier;
    PairModeOverride pair_mode = PairModeOverride::auto_mode;
    bool pair_requested = false;
    std::string api_host = "127.0.0.1";
    std::uint16_t api_port = 0; // 0 selects 8080 for worker, 8090 for router (replica).
};

struct LaunchPlanInput {
    std::string model_name;
    ModelMemoryEstimate memory;
    std::vector<DetectedNode> nodes;
    LinkSummary link;
    LaunchOverrides overrides;
};

struct NodePlanEntry {
    std::string id;
    std::string label;
    NodeRole role = NodeRole::idle;
    std::uint64_t total_bytes = 0;
    std::uint64_t free_bytes = 0;
    std::uint64_t required_bytes = 0;
    std::uint64_t margin_bytes = 0;
    bool is_uma = false;
    bool fits = false;
    std::string execution_identity;
};

struct LaunchPlan {
    LaunchMode mode = LaunchMode::refuse_does_not_fit;
    std::string model_name; // Always equals input.model_name (never silently switches models).
    LaunchProfile profile = LaunchProfile::exact;
    std::uint32_t context = 0;
    std::uint32_t slots = 0;
    bool drafter = false;
    bool disk_tier = false;
    std::string api_url;
    std::string reason;
    std::string refusal_code;
    std::uint64_t whole_required_bytes = 0;
    std::uint64_t split_required_per_node_bytes = 0;
    std::vector<NodePlanEntry> nodes;
    LinkSummary link;

    [[nodiscard]] bool admitted() const noexcept { return mode != LaunchMode::refuse_does_not_fit; }
    [[nodiscard]] std::string format_startup_banner() const;
    [[nodiscard]] std::string format_explain() const;
    [[nodiscard]] serve::Json to_json() const;
};

[[nodiscard]] LaunchPlan build_launch_plan(const LaunchPlanInput& input);

} // namespace strix::cli
