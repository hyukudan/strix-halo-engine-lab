#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::ds41 {

inline constexpr std::string_view kDefaultImportStateV1Path = "/admin/import-state";
inline constexpr std::string_view kDefaultImportStateV2Path = "/admin/import-state/v2";
inline constexpr std::string_view kDefaultStateTransferV2Identity = "ds41-state-v1";

[[nodiscard]] inline std::string_view default_rtx_prefill_handoff_path(bool force_v1) noexcept {
    return force_v1 ? kDefaultImportStateV1Path : kDefaultImportStateV2Path;
}

[[nodiscard]] inline bool handoff_path_uses_v2(std::string_view path) noexcept {
    if (const auto q = path.find_first_of("?#"); q != std::string_view::npos) path = path.substr(0, q);
    while (!path.empty() && path.back() == '/') path.remove_suffix(1U);
    return path == "/v2" || path.ends_with("/v2");
}

[[nodiscard]] inline bool handoff_url_uses_v2(std::string_view url) noexcept {
    const auto scheme = url.find("://");
    if (scheme == std::string_view::npos) return handoff_path_uses_v2(url);
    const auto slash = url.find('/', scheme + 3U);
    if (slash == std::string_view::npos) return false;
    return handoff_path_uses_v2(url.substr(slash));
}

// Normalizes either "/admin/import-state" or "/admin/import-state/v2" (with optional trailing '/')
// to "/admin/import-state/v2/<tx_id>/" without duplicating "/v2".
[[nodiscard]] inline std::string state_transfer_v2_base_path(std::string_view endpoint_path, std::string_view tx_id) {
    if (const auto q = endpoint_path.find_first_of("?#"); q != std::string_view::npos)
        endpoint_path = endpoint_path.substr(0, q);
    while (!endpoint_path.empty() && endpoint_path.back() == '/') endpoint_path.remove_suffix(1U);
    std::string out(endpoint_path);
    if (!handoff_path_uses_v2(out)) out += "/v2";
    out += '/';
    out += tx_id;
    out += '/';
    return out;
}

// Derives the monolithic v1 fallback URL by stripping a trailing "/v2" segment from a v2 handoff URL.
// Returns empty string when url does not target a "/v2" path.
[[nodiscard]] inline std::string state_transfer_v1_fallback_url(std::string_view url) {
    const auto scheme = url.find("://");
    const std::size_t path_begin = (scheme == std::string_view::npos) ? 0U : url.find('/', scheme + 3U);
    if (path_begin == std::string_view::npos) return {};
    const auto suffix_pos = url.find_first_of("?#", path_begin);
    std::string_view path = (suffix_pos == std::string_view::npos)
        ? url.substr(path_begin)
        : url.substr(path_begin, suffix_pos - path_begin);
    const std::string_view tail = (suffix_pos == std::string_view::npos) ? std::string_view{} : url.substr(suffix_pos);
    while (!path.empty() && path.back() == '/') path.remove_suffix(1U);
    if (path != "/v2" && !path.ends_with("/v2")) return {};
    path.remove_suffix(3U);
    std::string out(url.substr(0, path_begin));
    if (path.empty()) out += '/';
    else out += path;
    out += tail;
    return out;
}

struct StateTransferSection { std::string name; std::uint64_t bytes = 0; };
struct StateTransferSlice {
    std::string section;
    std::uint64_t section_offset = 0, file_offset = 0, bytes = 0;
};
struct StateTransferPlan {
    std::uint32_t position = 0;
    std::vector<StateTransferSection> sections;
    std::vector<StateTransferSlice> slices;  // in original v1 file order
};

// Structural framing only: callers must use the native v1 reader for semantic validation.
// No bytes are normalized, omitted, or regenerated. Slices concatenate to the original file.
inline StateTransferPlan plan_state_transfer_v1(std::span<const std::uint8_t> data) {
    const auto check = [](bool good) { if (!good) throw std::invalid_argument("invalid v1 state transfer framing"); };
    check(data.size() >= 48U && data.size() <= (1536ULL << 20U));
    constexpr char magic[] = "DS41ATST";
    for (unsigned i = 0; i < 8U; ++i) check(data[i] == static_cast<std::uint8_t>(magic[i]));
    std::size_t at = 8U;
    const auto read = [&](unsigned bytes) {
        check(bytes <= data.size() - at);
        std::uint64_t value = 0;
        for (unsigned i = 0; i < bytes; ++i) value |= std::uint64_t{data[at++]} << (i * 8U);
        return value;
    };
    check(read(4) == 1U);
    StateTransferPlan plan;
    plan.position = static_cast<std::uint32_t>(read(4));
    check(plan.position > 0U && plan.position <= 2097152U);
    (void)read(4);  // next token
    const auto layers = read(4);
    check(layers > 0U && layers <= 64U);
    std::uint64_t previous = 0, final_bytes = 0;
    const auto final_to = [&](std::uint64_t end) {
        if (end > previous) {
            plan.slices.push_back({"final", final_bytes, previous, end - previous});
            final_bytes += end - previous;
        }
        previous = end;
    };
    for (std::uint64_t layer = 0; layer < layers; ++layer) {
        (void)read(1); (void)read(4);  // flags and compression ratio
        for (unsigned field = 0; field < 5U; ++field) {
            const auto count = read(8);
            const std::uint64_t width = field >= 3U ? 4U : 1U;
            check(count <= (data.size() - at) / width);
            const auto bytes = count * width;
            if ((field == 1U || field == 2U) && bytes != 0U) {
                final_to(at);
                const auto name = std::string(field == 1U ? "kv." : "idx.") + std::to_string(layer);
                plan.sections.push_back({name, bytes});
                plan.slices.push_back({name, 0, at, bytes});
                previous = at + bytes;
            }
            at += static_cast<std::size_t>(bytes);
        }
    }
    check(read(8) == plan.position);
    check(std::uint64_t{plan.position} * 4U + 16U == data.size() - at);
    final_to(data.size());
    plan.sections.push_back({"final", final_bytes});
    return plan;
}

}  // namespace strix::ds41
