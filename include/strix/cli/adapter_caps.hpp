#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace strix::cli {

struct CompiledBackendFlags {
    // True when populated from an explicit manifest or caller; false when unknown.
    bool capabilities_known = true;
    bool hip = false;
    bool cuda = false;
    bool intel = false;
    bool vulkan = false;
    bool metal = false;
    bool tierstream = false;
    bool trellis = false;
    // Model families with compiled-in serving adapters (e.g. "qwen", "minimax", "gemma4").
    std::vector<std::string> serve_adapters;
};

struct AdapterCapability {
    std::string binary;
    std::string family;
    std::string backend;
    bool binary_exists = false;
    bool backend_compiled = false;
    bool adapter_compiled = false;
    bool tierstream_compiled = false;
    bool trellis_compiled = false;
    std::string source; // "compile_flags", "manifest", or "none"
};

struct AdapterProbeResult {
    bool ok = false;
    std::string reason;
    AdapterCapability capability;
};

// Returns backend/adapter flags compiled into the current binary via preprocessor macros.
[[nodiscard]] CompiledBackendFlags compiled_backend_flags_from_build();

// Parses a key=value build/capability manifest (e.g., build-hip.txt or *.caps.txt).
// Recognized keys:
//   hip, cuda, intel, vulkan, metal, tierstream, trellis  (values: 1/0/on/off/true/false)
//   serve_adapters  (comma- or semicolon-separated family names)
[[nodiscard]] std::optional<CompiledBackendFlags> parse_adapter_manifest(std::string_view text);

[[nodiscard]] std::optional<CompiledBackendFlags> load_adapter_manifest(const std::filesystem::path& path);

// Checks real compiled backend/adapter flags rather than binary file existence alone.
[[nodiscard]] AdapterProbeResult probe_adapter_capability(std::string_view binary_name,
                                                          std::string_view family,
                                                          std::string_view backend,
                                                          bool binary_exists,
                                                          const CompiledBackendFlags& flags,
                                                          bool require_tierstream = false,
                                                          bool require_trellis = false,
                                                          std::string_view source = "compile_flags");

[[nodiscard]] std::string format_adapter_refusal(const AdapterProbeResult& result);

} // namespace strix::cli
