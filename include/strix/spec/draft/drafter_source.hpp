#pragma once

// Where a model's sidecar drafter (an MTP block, a draft head) comes from, for every entry point (command line and
// server) and every backend. An explicit file wins, an explicit "off" refuses any drafter, and otherwise a drafter is
// looked for beside the checkpoint only when speculation was asked for (auto): the file name is the model's data (its
// TOML / registry entry), never a backend's guess. The receipt line names the source, so a run that drafted and one
// that did not can never be confused.
//
// Without a sidecar drafter a speculating route still drafts from the request's own context (n-gram / copy spans, the
// shared cohort and serial drafters): source "absent" (auto found no sidecar), "rejected" (the sidecar beside the
// model failed the model's validation: decline_drafter(), with its reason) and "context" (a route that never loads a
// sidecar, e.g. a server) all mean context drafts only. An explicit file is never declined: its errors are the run's.

#include "strix/weight/local_model_assets.hpp"

#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace strix::spec {

enum class DrafterSource { off, explicit_file, beside_model, absent, rejected, context, not_requested, embedded, sibling_directory, hub_snapshot };

struct DrafterRequest {
    std::string_view file{};   // an explicit drafter file (empty: none given)
    bool off = false;          // the drafter was switched off explicitly
    bool speculating = false;  // speculation is on (auto): a drafter beside the model is used when present
};

[[nodiscard]] inline bool drafter_option_off(std::string_view option, std::string_view value) {
    if (value.empty() || value.starts_with("--"))
        throw std::invalid_argument(std::string(option) + " requires a path or off");
    return value == "off";
}

struct ResolvedDrafter {
    std::string path;  // empty: no drafter
    DrafterSource source = DrafterSource::not_requested;
    std::string reason;  // why a sidecar beside the model was rejected (source rejected)
    [[nodiscard]] bool enabled() const noexcept { return !path.empty(); }
};

[[nodiscard]] inline std::string_view drafter_source_name(DrafterSource source) noexcept {
    switch (source) {
    case DrafterSource::off: return "off";
    case DrafterSource::explicit_file: return "explicit";
    case DrafterSource::beside_model: return "beside-model";
    case DrafterSource::sibling_directory: return "sibling-directory";
    case DrafterSource::hub_snapshot: return "hub-snapshot";
    case DrafterSource::embedded: return "embedded";
    case DrafterSource::absent: return "absent";
    case DrafterSource::rejected: return "rejected";
    case DrafterSource::context: return "context";
    case DrafterSource::not_requested: return "not-requested";
    }
    return "unknown";
}

// Keep the path the caller opened, including any symlinks. The installation
// next to that directory is named <model-directory>-<drafter>.
[[nodiscard]] inline std::filesystem::path drafter_sibling_directory(const std::filesystem::path& model_directory,
                                                                      std::string_view suffix) {
    if (suffix.empty()) return {};
    std::error_code error;
    auto directory = std::filesystem::absolute(model_directory.empty() ? std::filesystem::path(".") : model_directory,
                                               error).lexically_normal();
    if (error) return {};
    if (!directory.has_filename()) directory = directory.parent_path();
    if (!directory.has_filename()) return {};
    auto sibling = directory.filename();
    sibling += "-";
    sibling += std::filesystem::path(suffix);
    return directory.parent_path() / sibling;
}

[[nodiscard]] inline bool is_auto_drafter(DrafterSource source) noexcept {
    return source == DrafterSource::beside_model || source == DrafterSource::sibling_directory ||
           source == DrafterSource::embedded || source == DrafterSource::hub_snapshot;
}

// checkpoint: the model's checkpoint file (its directory holds the sidecar); file_name: the model's sidecar name.
// An explicit file is returned as given (its loader reports a missing file); "off" with a file is refused.
[[nodiscard]] inline ResolvedDrafter resolve_drafter_file(const DrafterRequest& request,
                                                          const std::filesystem::path& checkpoint,
                                                          std::string_view file_name) {
    if (request.off && !request.file.empty())
        throw std::invalid_argument("a drafter file and drafter off are exclusive");
    if (request.off) return {{}, DrafterSource::off, {}};
    if (!request.file.empty()) return {std::string(request.file), DrafterSource::explicit_file, {}};
    if (!request.speculating || file_name.empty()) return {{}, DrafterSource::not_requested, {}};
    std::error_code error;
    const auto base = std::filesystem::is_directory(checkpoint, error) ? checkpoint : checkpoint.parent_path();
    const auto beside = base / std::filesystem::path(file_name);
    if (std::filesystem::is_regular_file(beside, error)) return {beside.string(), DrafterSource::beside_model, {}};
    return {{}, DrafterSource::absent, {}};
}

// A drafter that is a directory (a block drafter: config.json + its weights), looked for beside the checkpoint under
// the model's registry name (dir_name, relative to the checkpoint's directory); same rules as resolve_drafter_file.
// If a sibling suffix is declared, also try the model-qualified sibling directory.
// Present = the directory holds config.json; the engine never fetches it.
[[nodiscard]] inline ResolvedDrafter resolve_drafter_dir(const DrafterRequest& request,
                                                         const std::filesystem::path& checkpoint,
                                                         std::string_view dir_name,
                                                         std::string_view sibling_suffix = {},
                                                         std::string_view model_name = {},
                                                         std::string_view published_name = {},
                                                         std::string_view hub_repo = {}) {
    if (request.off && !request.file.empty())
        throw std::invalid_argument("a drafter directory and drafter off are exclusive");
    if (request.off) return {{}, DrafterSource::off, {}};
    if (!request.file.empty()) return {std::string(request.file), DrafterSource::explicit_file, {}};
    if (!request.speculating || dir_name.empty()) return {{}, DrafterSource::not_requested, {}};
    namespace fs = std::filesystem;
    namespace local = weight::local_assets;
    const auto has_config = [](const fs::path& dir) { return local::is_file(dir / "config.json"); };
    const auto model = checkpoint.parent_path();
    const auto beside = model / dir_name;
    auto reason = "searched " + (beside / "config.json").string();
    const auto directory = [&](const fs::path& path, DrafterSource source) -> ResolvedDrafter {
        bool ambiguous = false;
        const auto found = local::named_child(path, has_config, &ambiguous);
        if (!found.empty()) return {found.string(), source, {}};
        if (ambiguous) return {{}, DrafterSource::rejected, "ambiguous drafter directory " + path.string()};
        return {};
    };
    if (auto found = directory(beside, DrafterSource::beside_model); found.source != DrafterSource::not_requested)
        return found;
    if (!sibling_suffix.empty()) {
        const auto sibling = drafter_sibling_directory(model, sibling_suffix);
        if (!sibling.empty()) {
            if (auto found = directory(sibling, DrafterSource::sibling_directory);
                found.source != DrafterSource::not_requested)
                return found;
            reason += ", " + (sibling / "config.json").string();
            for (const auto name : {model_name, published_name}) {
                if (name.empty()) continue;
                const auto alias = sibling.parent_path() / (std::string(name) + "-" + std::string(sibling_suffix));
                if (alias == sibling) continue;
                if (auto found = directory(alias, DrafterSource::sibling_directory);
                    found.source != DrafterSource::not_requested)
                    return found;
                reason += ", " + (alias / "config.json").string();
            }
        }
    }
    const auto repo_name = local::cache_repo_name(hub_repo);
    if (!repo_name.empty()) {
        // A lexical checkpoint snapshot can be under a different cache root than HF_HUB_CACHE.
        const auto snapshots = model.parent_path();
        const auto repo = snapshots.parent_path();
        const auto checkpoint_hub = snapshots.filename() == "snapshots" && repo.filename().string().starts_with("models--")
            ? repo.parent_path() : fs::path{};
        const auto hub = local::hub_cache();
        for (const auto& root : {checkpoint_hub, hub == checkpoint_hub ? fs::path{} : hub}) {
            if (root.empty()) continue;
            const auto draft_repo = root / repo_name;
            bool ambiguous = false;
            if (const auto found = local::snapshot(draft_repo, has_config, &ambiguous); !found.empty())
                return {found.string(), DrafterSource::hub_snapshot, {}};
            if (ambiguous) return {{}, DrafterSource::rejected, "ambiguous cached snapshots in " + draft_repo.string()};
            reason += ", " + (draft_repo / "snapshots" / "*" / "config.json").string();
        }
    }
    return {{}, DrafterSource::absent, std::move(reason)};
}

// A sidecar found beside the model that the model's loader cannot use (unreadable, wrong schema): the run keeps its
// context drafts and says why. An explicit file is not declined (its loader error stands).
[[nodiscard]] inline ResolvedDrafter decline_drafter(const ResolvedDrafter& drafter, std::string reason) {
    if (!is_auto_drafter(drafter.source))
        throw std::logic_error("only an automatically discovered drafter is declined");
    return {{}, DrafterSource::rejected, std::move(reason)};
}

[[nodiscard]] inline std::string missing_block_drafter_warning(const ResolvedDrafter& block) {
    if (block.source != DrafterSource::absent && block.source != DrafterSource::rejected) return {};
    return "WARN: DFlash drafter " + std::string(drafter_source_name(block.source)) + " (" + block.reason +
        "). Install config.json and model.safetensors together at a searched location or use --dflash DIR."
        " Use --dflash off to select fallback drafting explicitly.";
}

// "strix-speculation-drafter/v1 route=<route> source=<source> file=<name>" (file=- without a drafter), then
// " reason=<text>" for a rejected sidecar.
[[nodiscard]] inline std::string drafter_receipt(std::string_view route, const ResolvedDrafter& drafter) {
    std::string line = "strix-speculation-drafter/v1 route=";
    line += route;
    line += " source=";
    line += drafter_source_name(drafter.source);
    line += " file=";
    line += drafter.enabled() ? std::filesystem::path(drafter.path).filename().string() : std::string("-");
    if (drafter.source == DrafterSource::hub_snapshot) {
        line += " path=";
        line += std::filesystem::absolute(drafter.path).string();
    }
    if (!drafter.reason.empty()) {
        line += " reason=";
        line += drafter.reason;
    }
    return line;
}

}  // namespace strix::spec
