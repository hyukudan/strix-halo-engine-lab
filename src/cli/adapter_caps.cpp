#include "strix/cli/adapter_caps.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iterator>

namespace strix::cli {
namespace {

std::string to_lower(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (unsigned char c : input) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string trim(std::string_view input) {
    const auto first = input.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    const auto last = input.find_last_not_of(" \t\r\n");
    return std::string(input.substr(first, last - first + 1));
}

bool parse_bool_token(std::string_view raw, bool& out) {
    const auto v = to_lower(trim(raw));
    if (v == "1" || v == "on" || v == "true" || v == "yes") {
        out = true;
        return true;
    }
    if (v == "0" || v == "off" || v == "false" || v == "no") {
        out = false;
        return true;
    }
    return false;
}

bool has_backend(const CompiledBackendFlags& flags, std::string_view backend) {
    const auto b = to_lower(backend);
    if (b == "cpu" || b == "host") return true;
    if (b == "hip") return flags.hip;
    if (b == "cuda") return flags.cuda;
    if (b == "intel") return flags.intel;
    if (b == "vulkan") return flags.vulkan;
    if (b == "metal") return flags.metal;
    return false;
}

bool has_adapter(const CompiledBackendFlags& flags, std::string_view family) {
    const auto target = to_lower(family);
    for (const auto& item : flags.serve_adapters) {
        if (to_lower(item) == target) return true;
    }
    return false;
}

} // namespace

CompiledBackendFlags compiled_backend_flags_from_build() {
    // No compile-time backend/adapter macro contract exists uniformly across the tree.
    // Report unknown honestly so callers without a build manifest do not falsely refuse
    // valid GPU builds. Prefer load_adapter_manifest() against build-<component>.txt.
    CompiledBackendFlags flags;
    flags.capabilities_known = false;
    return flags;
}

std::optional<CompiledBackendFlags> parse_adapter_manifest(std::string_view text) {
    CompiledBackendFlags flags;
    bool recognized = false;
    std::size_t start = 0;
    while (start <= text.size()) {
        const auto nl = text.find('\n', start);
        const auto line_view = nl == std::string_view::npos ? text.substr(start) : text.substr(start, nl - start);
        start = nl == std::string_view::npos ? text.size() + 1 : nl + 1;

        const auto line = trim(line_view);
        if (line.empty() || line.starts_with('#')) continue;
        // Support both `key=value` and packaging `build-<flavor>.txt` `key: value` lines.
        const auto sep = line.find_first_of("=:");
        if (sep == std::string::npos) continue;

        const auto key = to_lower(trim(std::string_view(line).substr(0, sep)));
        const auto val = trim(std::string_view(line).substr(sep + 1));

        bool b = false;
        if (key == "build-mode") {
            const auto mode = to_lower(val);
            if (mode == "host") {
                flags.hip = false;
                flags.cuda = false;
                recognized = true;
            } else if (mode == "hip") {
                flags.hip = true;
                recognized = true;
            } else if (mode == "cuda" || mode == "cuda-qwen" || mode.starts_with("cuda-")) {
                flags.cuda = true;
                recognized = true;
            }
        } else if (key == "hip" && parse_bool_token(val, b)) { flags.hip = b; recognized = true; }
        else if (key == "cuda" && parse_bool_token(val, b)) { flags.cuda = b; recognized = true; }
        else if (key == "intel" && parse_bool_token(val, b)) { flags.intel = b; recognized = true; }
        else if (key == "vulkan" && parse_bool_token(val, b)) { flags.vulkan = b; recognized = true; }
        else if (key == "metal" && parse_bool_token(val, b)) { flags.metal = b; recognized = true; }
        else if (key == "tierstream" && parse_bool_token(val, b)) { flags.tierstream = b; recognized = true; }
        else if (key == "trellis" && parse_bool_token(val, b)) { flags.trellis = b; recognized = true; }
        else if (key == "serve_adapters") {
            recognized = true;
            std::size_t p = 0;
            while (p <= val.size()) {
                const auto csep = val.find_first_of(",;", p);
                const auto token = trim(csep == std::string::npos
                    ? std::string_view(val).substr(p)
                    : std::string_view(val).substr(p, csep - p));
                if (!token.empty()) {
                    const auto lower = to_lower(token);
                    if (std::find(flags.serve_adapters.begin(), flags.serve_adapters.end(), lower) ==
                        flags.serve_adapters.end()) {
                        flags.serve_adapters.push_back(lower);
                    }
                }
                if (csep == std::string::npos) break;
                p = csep + 1;
            }
        }
    }
    if (!recognized) return std::nullopt;
    flags.capabilities_known = true;
    return flags;
}

std::optional<CompiledBackendFlags> load_adapter_manifest(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::nullopt;
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return parse_adapter_manifest(text);
}

AdapterProbeResult probe_adapter_capability(std::string_view binary_name,
                                            std::string_view family,
                                            std::string_view backend,
                                            bool binary_exists,
                                            const CompiledBackendFlags& flags,
                                            bool require_tierstream,
                                            bool require_trellis,
                                            std::string_view source) {
    AdapterCapability cap;
    cap.binary = std::string(binary_name);
    cap.family = std::string(family);
    cap.backend = std::string(backend);
    cap.binary_exists = binary_exists;
    cap.backend_compiled = has_backend(flags, backend);
    cap.adapter_compiled = has_adapter(flags, family);
    cap.tierstream_compiled = flags.tierstream;
    cap.trellis_compiled = flags.trellis;
    cap.source = std::string(source);

    if (!binary_exists) {
        return {false, "executable '" + cap.binary + "' is not installed", std::move(cap)};
    }
    if (!flags.capabilities_known) {
        cap.source = "unknown";
        return {true, {}, std::move(cap)};
    }
    if (!cap.backend_compiled) {
        return {false,
                "executable '" + cap.binary + "' exists, but backend '" + cap.backend +
                    "' is not compiled into this build (source: " + cap.source + ")",
                std::move(cap)};
    }
    const bool is_shell = cap.binary == "strix-serve" || cap.binary == "strix-serve.exe";
    if (is_shell && !cap.adapter_compiled) {
        return {false,
                "executable '" + cap.binary + "' exists, but serving adapter for family '" +
                    cap.family + "' is not compiled in (source: " + cap.source + ")",
                std::move(cap)};
    }
    if (require_tierstream && !cap.tierstream_compiled) {
        return {false,
                "executable '" + cap.binary + "' requires TierStream, which is not compiled in (source: " +
                    cap.source + ")",
                std::move(cap)};
    }
    if (require_trellis && !cap.trellis_compiled) {
        return {false,
                "executable '" + cap.binary + "' requires trellis, which is not compiled in (source: " +
                    cap.source + ")",
                std::move(cap)};
    }
    return {true, {}, std::move(cap)};
}

std::string format_adapter_refusal(const AdapterProbeResult& result) {
    if (result.ok) return {};
    return "refused " + result.capability.family + "/" + result.capability.backend + ": " + result.reason;
}

} // namespace strix::cli
