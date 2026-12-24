#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::serve {

enum class PlanClass : std::uint8_t {
    sequential,
    sections,
    contract
};

enum class PlanClassHint : std::uint8_t {
    auto_select,
    list,
    code
};

struct PlanUnit {
    std::string id;
    std::string opening;
    std::string duty;
    std::uint32_t size = 1;
};

struct ShellPiece {
    std::string file;
    std::string text;
    std::optional<std::size_t> unit;
};

struct SkeletonPlan {
    PlanClass kind = PlanClass::sequential;
    std::vector<std::string> decisions;
    std::vector<PlanUnit> units;
    std::vector<ShellPiece> shell;
};

class PlanParser {
public:
    enum class Status : std::uint8_t {
        more,
        sequential,
        complete,
        invalid
    };

    explicit PlanParser(bool thinking_open = false);
    void reset(bool thinking_open = false);

    Status feed(std::string_view text);
    Status finish();
    const SkeletonPlan& plan() const { return plan_; }
    std::string_view error() const { return error_; }

private:
    Status set_invalid(std::string_view message);
    Status parse_buffer(bool eof);

    std::string buffer_;
    SkeletonPlan plan_{};
    std::string error_{};
    Status status_ = Status::more;
    bool thinking_open_ = false;
};

std::string build_v2_planner_prompt(
    std::size_t max_units,
    bool allow_seq,
    PlanClassHint hint = PlanClassHint::auto_select);

inline constexpr std::size_t kDefaultMaxShellBytes = 1536U;
inline constexpr std::size_t kMinMaxShellBytes = 256U;
inline constexpr std::size_t kMaxShellBytesCap = 16384U;

std::string build_compact_code_contract(
    const SkeletonPlan& plan,
    std::size_t max_shell_bytes = kDefaultMaxShellBytes);

std::vector<std::uint32_t> split_weighted_budgets(
    const SkeletonPlan& plan,
    std::uint32_t total_budget,
    std::uint32_t min_unit_tokens = 128U);

std::size_t merge_excess_units(
    SkeletonPlan& plan,
    std::uint32_t total_budget,
    std::uint32_t min_unit_tokens = 128U);

std::string strip_code_fence(std::string_view text);

bool validate_code_unit(std::string_view text, std::string& reason);

std::string stitch_contract_plan(
    const SkeletonPlan& plan,
    std::span<const std::string> unit_bodies);

bool is_safe_relative_path(std::string_view path);

} // namespace strix::serve
