#pragma once

#include "strix/model_registry.hpp"

#include <algorithm>
#include <span>
#include <string_view>

namespace strix::model {

// A catalog entry references the owning TOML records. The engine key names a
// possible installer, never a promise of a built service or an admitted shape.
struct ModelBinding {
    std::string_view id, family, engine_key;
    bool inspection_only;

    [[nodiscard]] bool describes(const model_registry::Entry& entry) const noexcept {
        return entry.id == id && entry.family == family;
    }
};

[[nodiscard]] std::span<const ModelBinding> bindings() noexcept;

enum class LaunchKind { native, pair_rank, service_shell };

// Argument projection for a family product. Several descriptions can name the
// same source, and a description without that entry point cannot inherit it.
struct LaunchRoute {
    std::string_view family, source, binary, backend, function;
    std::string_view model_flag, serve_flag, host_flag, port_flag;
    enum Pair { none, ranked, positional, world } pair;
    bool rtx_assets;
    LaunchKind kind;
    std::string_view leader_port;
    bool text_prompt = false;

    [[nodiscard]] bool matches(const model_registry::Entry& entry, bool serving,
                               std::string_view requested_backend) const {
        if (family != entry.family || (function == "serve") != serving ||
            (!requested_backend.empty() && requested_backend != backend) ||
            std::ranges::find(entry.apps, source) == entry.apps.end()) return false;
        // A private registry can supply additional descriptions. Built-in IDs
        // keep their declared family and cannot turn an inspection into a run.
        const auto catalog = bindings();
        const auto row = std::ranges::find(catalog, entry.id, &ModelBinding::id);
        return row == catalog.end() || (row->describes(entry) && !row->inspection_only);
    }
};

// Read-only build declarations supplied by strix_cli. The launcher still
// checks the support matrix, architecture and installed executable.
[[nodiscard]] std::span<const LaunchRoute> launch_routes() noexcept;

} // namespace strix::model
