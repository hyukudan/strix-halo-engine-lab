#pragma once

// Shared DeepSeek-V4.1 checkpoint revision matching for companion packs (WeightOverlay, TrellisPack, DSpark drafter).
// Header-only with zero extra link dependencies so host-only defaults tests, loaders, HIP and CUDA binaries all share
// one contract (Shared code first).

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace strix::deepseek41 {

// Admitted DeepSeek V4.1 Flash source revisions (`general.source.revision`).
// 1017 remains the pinned package revision; 1214 is admitted for direct HF conversion.
inline constexpr std::string_view pinned_source_revision = "1bae0e1088993b9b82de08f59de5be5a34e42170";
inline constexpr std::string_view pinned_source_revision_1214 = "8108c1f477ea07125394e8be834696f6f9b13cfe";
inline constexpr std::array<std::string_view, 2> admitted_source_revisions{{pinned_source_revision, pinned_source_revision_1214}};

namespace detail {

[[nodiscard]] inline std::string_view rev_basename(std::string_view path_or_name) noexcept {
    const auto slash = path_or_name.find_last_of("/\\");
    return slash == std::string_view::npos ? path_or_name : path_or_name.substr(slash + 1U);
}

[[nodiscard]] inline bool rev_has_token(std::string_view text, std::string_view token) noexcept {
    std::size_t pos = 0;
    while ((pos = text.find(token, pos)) != std::string_view::npos) {
        const bool left_ok = pos == 0U || text[pos - 1U] == '-' || text[pos - 1U] == '_' || text[pos - 1U] == '.';
        const std::size_t end = pos + token.size();
        const bool right_ok = end == text.size() || text[end] == '-' || text[end] == '_' || text[end] == '.';
        if (left_ok && right_ok) return true;
        pos = end;
    }
    return false;
}

[[nodiscard]] inline std::string_view rev_model_prefix(std::string_view model_path) noexcept {
    auto base = rev_basename(model_path);
    if (base.ends_with(".gguf")) base.remove_suffix(5U);
    const auto dash = base.rfind('-');
    if (dash != std::string_view::npos && dash + 1U < base.size()) {
        const auto tail = base.substr(dash + 1U);
        if (tail == "Q2" || tail == "Q4" || tail == "Q8" || tail == "BF16" || tail == "FP8" ||
            tail == "NVFP4" || tail == "MXFP4" || tail == "Q2_K" || tail == "IQ2_XXS")
            return base.substr(0U, dash);
    }
    return base;
}

[[nodiscard]] inline std::string rev_trim_ascii(std::string s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1U);
}

[[nodiscard]] inline std::string rev_json_string(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    std::size_t pos = json.find(needle);
    if (pos == std::string_view::npos) return {};
    pos = json.find(':', pos + needle.size());
    if (pos == std::string_view::npos) return {};
    pos = json.find('"', pos + 1U);
    if (pos == std::string_view::npos) return {};
    const std::size_t start = pos + 1U;
    std::size_t end = start;
    while (end < json.size() && json[end] != '"') {
        if (json[end] == '\\' && end + 1U < json.size()) end += 2U;
        else ++end;
    }
    return end < json.size() ? std::string(json.substr(start, end - start)) : std::string();
}

[[nodiscard]] inline std::size_t gguf_scalar_bytes(std::uint32_t type) noexcept {
    switch (type) {
    case 0: case 1: case 7: return 1U;       // UINT8, INT8, BOOL
    case 2: case 3: return 2U;               // UINT16, INT16
    case 4: case 5: case 6: return 4U;       // UINT32, INT32, FLOAT32
    case 10: case 11: case 12: return 8U;    // UINT64, INT64, FLOAT64
    default: return 0U;
    }
}

[[nodiscard]] inline bool read_le_u32(std::ifstream& in, std::uint32_t& out) {
    std::uint8_t b[4]{};
    if (!in.read(reinterpret_cast<char*>(b), 4)) return false;
    out = static_cast<std::uint32_t>(b[0]) | (static_cast<std::uint32_t>(b[1]) << 8U) |
          (static_cast<std::uint32_t>(b[2]) << 16U) | (static_cast<std::uint32_t>(b[3]) << 24U);
    return true;
}

[[nodiscard]] inline bool read_le_u64(std::ifstream& in, std::uint64_t& out) {
    std::uint8_t b[8]{};
    if (!in.read(reinterpret_cast<char*>(b), 8)) return false;
    out = 0;
    for (int i = 0; i < 8; ++i) out |= static_cast<std::uint64_t>(b[i]) << (8U * static_cast<unsigned>(i));
    return true;
}

[[nodiscard]] inline bool skip_gguf_value(std::ifstream& in, std::uint32_t type, int depth = 0) {
    if (depth > 4) return false;
    if (const auto sz = gguf_scalar_bytes(type); sz != 0U) {
        in.seekg(static_cast<std::streamoff>(sz), std::ios::cur);
        return static_cast<bool>(in);
    }
    if (type == 8U) {  // STRING
        std::uint64_t len = 0;
        if (!read_le_u64(in, len) || len > (1ULL << 28U)) return false;
        in.seekg(static_cast<std::streamoff>(len), std::ios::cur);
        return static_cast<bool>(in);
    }
    if (type == 9U) {  // ARRAY
        std::uint32_t elem_type = 0;
        std::uint64_t count = 0;
        if (!read_le_u32(in, elem_type) || !read_le_u64(in, count)) return false;
        if (const auto sz = gguf_scalar_bytes(elem_type); sz != 0U) {
            if (count > (1ULL << 30U)) return false;
            in.seekg(static_cast<std::streamoff>(count * sz), std::ios::cur);
            return static_cast<bool>(in);
        }
        if (count > (1ULL << 22U)) return false;
        for (std::uint64_t i = 0; i < count; ++i)
            if (!skip_gguf_value(in, elem_type, depth + 1)) return false;
        return true;
    }
    return false;
}

}  // namespace detail

// Infers a known checkpoint source revision from a file path / name when GGUF metadata is unavailable
// (e.g. "...-1017-..." -> pinned_source_revision, "...-1214-..." -> pinned_source_revision_1214; "" if none).
[[nodiscard]] inline std::string infer_source_revision_from_filename(std::string_view path_or_name) {
    const auto base = detail::rev_basename(path_or_name);
    if (detail::rev_has_token(base, "1214")) return std::string(pinned_source_revision_1214);
    if (detail::rev_has_token(base, "1017")) return std::string(pinned_source_revision);
    return {};
}

// Returns true iff a companion pack / drafter is compatible with the base model's checkpoint revision.
// Legacy unversioned packs (no source revision metadata or filename tag) are admitted only for 1017 (or synthetic
// test models without a revision), never for 1214 or other newer revisions.
[[nodiscard]] inline bool pack_matches_base_revision(std::string_view base_revision, std::string_view base_path,
                                                     std::string_view pack_revision, std::string_view pack_path) noexcept {
    const std::string base_inferred = base_revision.empty() ? infer_source_revision_from_filename(base_path) : std::string();
    const std::string pack_inferred = pack_revision.empty() ? infer_source_revision_from_filename(pack_path) : std::string();
    const std::string_view eff_base = base_revision.empty() ? std::string_view(base_inferred) : base_revision;
    const std::string_view eff_pack = pack_revision.empty() ? std::string_view(pack_inferred) : pack_revision;
    if (!eff_base.empty() && !eff_pack.empty()) return eff_base == eff_pack;
    // Unversioned legacy packs (c-u6.gguf, ours-K4/K5, unversioned 1017 sidecars) belong to 1017 only.
    if (!eff_base.empty() && eff_pack.empty()) return eff_base == pinned_source_revision;
    return true;
}

// Selects the best matching drafter file ending with `suffix` in `directory` for `model_path`. Prefers exact
// model stem prefix match, rejects checkpoint revision mismatches (e.g. 1017 drafter on a 1214 target), and keeps
// deterministic alphabetical ordering among equally matching candidates.
[[nodiscard]] inline std::string select_matching_drafter(
    const std::string& directory, std::string_view model_path, std::string_view suffix,
    std::vector<std::string> names, std::string_view model_revision,
    const std::function<bool(const std::string&)>& is_file,
    const std::function<std::string(const std::string&)>& read_revision = {}) {
    std::sort(names.begin(), names.end());
    const auto prefix = detail::rev_model_prefix(model_path);
    std::string fallback;
    for (const auto& name : names) {
        if (!name.ends_with(suffix)) continue;
        const std::string full = directory.empty() ? name : directory + "/" + name;
        if (is_file && !is_file(full)) continue;
        const std::string pack_rev = read_revision ? read_revision(full) : std::string();
        if (!pack_matches_base_revision(model_revision, model_path, pack_rev, name)) continue;
        const std::string_view cand_prefix = std::string_view(name).substr(0U, name.size() - suffix.size());
        if (!prefix.empty() && cand_prefix == prefix) return full;
        if (fallback.empty()) fallback = full;
    }
    return fallback;
}

// Fast header-only GGUF reader for `general.source.revision` (or `ds41.requant.source_revision`).
// Returns empty string if the file is unreadable, not GGUF, or lacks the key.
[[nodiscard]] inline std::string read_gguf_source_revision(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    char magic[4]{};
    if (!in.read(magic, 4) || std::string_view(magic, 4) != "GGUF") return {};
    std::uint32_t version = 0;
    std::uint64_t tensor_count = 0, kv_count = 0;
    if (!detail::read_le_u32(in, version) || (version != 2U && version != 3U)) return {};
    if (!detail::read_le_u64(in, tensor_count) || !detail::read_le_u64(in, kv_count) || kv_count > 65536U) return {};
    std::string fallback;
    for (std::uint64_t i = 0; i < kv_count; ++i) {
        std::uint64_t klen = 0;
        if (!detail::read_le_u64(in, klen) || klen > 4096U) return fallback;
        std::string key(static_cast<std::size_t>(klen), '\0');
        if (!in.read(key.data(), static_cast<std::streamsize>(klen))) return fallback;
        std::uint32_t vtype = 0;
        if (!detail::read_le_u32(in, vtype)) return fallback;
        if (vtype == 8U && (key == "general.source.revision" || key == "ds41.requant.source_revision")) {
            std::uint64_t slen = 0;
            if (!detail::read_le_u64(in, slen) || slen > 4096U) return fallback;
            std::string val(static_cast<std::size_t>(slen), '\0');
            if (!in.read(val.data(), static_cast<std::streamsize>(slen))) return fallback;
            if (key == "general.source.revision") return val;
            fallback = std::move(val);
            continue;
        }
        if (!detail::skip_gguf_value(in, vtype)) return fallback;
    }
    return fallback;
}

// Reads an optional checkpoint source revision declared by a trellis pack directory (<dir>/source_revision.txt or
// safetensors __metadata__ "general.source.revision" / "source_revision"). Returns empty string for legacy unversioned packs.
[[nodiscard]] inline std::string read_trellis_dir_source_revision(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec) || ec) return {};
    for (const char* name : {"source_revision.txt", "SOURCE_REVISION"}) {
        const auto p = dir / name;
        if (std::filesystem::is_regular_file(p, ec) && !ec) {
            std::ifstream in(p);
            std::string line;
            if (std::getline(in, line)) {
                auto trimmed = detail::rev_trim_ascii(std::move(line));
                if (!trimmed.empty()) return trimmed;
            }
        }
    }
    std::vector<std::filesystem::path> shards;
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->is_regular_file(ec) && it->path().extension() == ".safetensors") shards.push_back(it->path());
    }
    std::sort(shards.begin(), shards.end());
    for (const auto& shard : shards) {
        std::ifstream in(shard, std::ios::binary);
        if (!in) continue;
        std::uint64_t hdr_len = 0;
        if (!detail::read_le_u64(in, hdr_len) || hdr_len == 0U || hdr_len > (16ULL << 20U)) continue;
        std::string hdr(static_cast<std::size_t>(hdr_len), '\0');
        if (!in.read(hdr.data(), static_cast<std::streamsize>(hdr_len))) continue;
        const auto meta_pos = hdr.find("\"__metadata__\"");
        if (meta_pos == std::string::npos) continue;
        const std::string_view tail(hdr.data() + meta_pos, hdr.size() - meta_pos);
        if (auto rev = detail::rev_json_string(tail, "general.source.revision"); !rev.empty()) return rev;
        if (auto rev = detail::rev_json_string(tail, "source_revision"); !rev.empty()) return rev;
    }
    return {};
}

}  // namespace strix::deepseek41
