#pragma once
// TOML stage lowering: a declared model (models/spec/*.toml, read by graph::load_model_decl / inspect_model_decl)
// resolved, stage by stage, to the rows of a backend's executable catalogue (src/exec/catalog.cpp). Host only.
// A stage binds the catalogue key (op, form, weight format): form is the stage's `entry` when declared, else its
// `form`; the weight format is the stage operand's resolved format per layer. A stage with kernels = 0 shares the
// previous stage's call (fused), and copy / clear / upload / download are executor commands, not catalogue rows.
// Backend rules translate the few keys whose catalogue row is spelled differently (lowering_rules).
#include "strix/exec/catalog.hpp"
#include "strix/graph/model_decl.hpp"

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::exec {

enum class LowerKind : std::uint8_t {
    entry,   // one catalogue row
    fused,   // runs inside the previous stage's row (kernels = 0)
    native,  // executor command: copy, clear, upload, download
};

// A key whose catalogue row differs from the declaration's (op, form, format).
struct LowerRule {
    graph::Op op;
    std::string_view form;
    graph::Format format;
    graph::Op catalogue_op;
    FormId catalogue_form;
    weight::FormatId weight;
};

enum class MissingCostPolicy : std::uint8_t {
    // Do not fabricate synthetic MACs when workload counts are absent: preserve explicit
    // positive custom entry costs, treat zero-work roofline estimates as unpriced, and
    // break ties by exactness -> launches -> profile operand peak -> capturability -> incumbent.
    prefer_qualified_incumbent,
    // When workload counts are absent, skip profile operand-peak tie-breaking and keep
    // the canonical incumbent order (subject to exactness, explicit custom cost, launches, capturability).
    strict_incumbent_only,
};

enum class SelectionFallbackReason : std::uint8_t {
    none,                         // Priced from concrete workload counts and profile/entry cost.
    missing_workload_counts,      // LaunchSite lacked macs/bytes counts; no synthetic MACs fabricated.
    unmeasured_arch_profile,      // Target profile supplied zero hardware rates (unqualified/unknown arch).
    missing_workload_and_profile, // Both workload counts and profile hardware rates were absent.
    cost_unpriced,                // All eligible candidates remained unpriced (+inf).
};

struct LoweredStage {
    std::string graph, stage;
    std::int32_t layer = -1;  // first layer (or -1 for an edge stage) the key was resolved on
    graph::Op op{};
    std::string form;         // the declaration's key form (entry, else form)
    graph::Format format = graph::Format::none;
    LowerKind kind = LowerKind::entry;
    KernelKey key{};
    const KernelEntry* entry = nullptr;  // set for kind == entry
    SelectionFallbackReason fallback_reason = SelectionFallbackReason::none;
};

struct Lowering {
    std::vector<LoweredStage> stages;  // one per (graph, stage, format), declaration order
    std::vector<std::string> missing;  // "graph/stage op:form/format" with no catalogue row
    [[nodiscard]] bool complete() const noexcept { return missing.empty(); }
};

struct LowerOptions {
    const device::Profile* profile = nullptr;       // optional device profile for cost comparison; null uses default_arch_profile
    bool allow_bit_changing = false;                // false: prefer bitwise-exact entries over bit-changing entries
    std::optional<CostCalibration> calibration{};   // optional roofline calibration; unset uses default_cost_calibration()
    MissingCostPolicy missing_cost_policy = MissingCostPolicy::prefer_qualified_incumbent;
    SelectionFallbackReason* fallback_reason = nullptr; // optional out-parameter for select_kernel()
};

// Default roofline cost calibration, honoring STRIX_EXEC_COST_ROOFLINE (default ON; =0 disables unpriced fallback).
[[nodiscard]] CostCalibration default_cost_calibration();

[[nodiscard]] std::span<const LowerRule> lowering_rules(Backend) noexcept;
// The catalogue weight format id of a declared operand format ({"", 0} for none).
[[nodiscard]] weight::FormatId format_id(graph::Format) noexcept;
// Selects the lowest-cost eligible catalogue entry across operand classes for (op, form, weight, rows, arch).
[[nodiscard]] const KernelEntry* select_kernel(const Catalog&, device::ArchMask, graph::Op, FormId,
                                               weight::FormatId, RowsClass, KernelKey& key,
                                               const LaunchSite& site = {}, LowerOptions options = {});
// Resolves every stage of every graph of the declaration at the given rows class (decode: r1).
[[nodiscard]] Lowering lower(const graph::ModelDecl&, Backend, device::ArchMask, RowsClass rows = RowsClass::r1,
                             LowerOptions options = {});

} // namespace strix::exec
