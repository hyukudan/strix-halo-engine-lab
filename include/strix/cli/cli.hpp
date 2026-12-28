#pragma once

#include "strix/cli/model_store.hpp"
#include "strix/model_binding.hpp"
#include "strix/profile/model_preset.hpp"
#include "strix/session/kv_precision.hpp"
#include "strix/support/matrix.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <string>
#include <vector>

namespace strix::cli {

enum class Verb { help, version, doctor, support, devices, models, inspect, plan, pull, run, serve };
enum class ModelsAction { list, verify, rm };

struct Request {
    Verb verb = Verb::help;
    std::string model, host, port, devices;
    std::uint32_t context = 0;
    bool devices_init = false;
    bool json = false, dry_run = false;
    std::vector<std::string> args;
    support::Filter support_filter;
    std::optional<profile::Name> profile;
    session::kv_precision::Request kv;
    bool native_profile = false;
    bool all_on = false;          // --all-on (or STRIX_ALL_ON=1): the shared resolver in strix/profile/all_on.hpp
    std::string all_on_band;      // --all-on-band any|prefill[:N]|decode[:N]
    std::string loop;             // --loop off|N|auto (or STRIX_LOOP): the shared resolver in strix/profile/loop.hpp
    std::string loop_exit;        // --loop-exit off|on (or STRIX_LOOP_EXIT): selective exit, same resolver
    bool print_effective_config = false;
    std::string backend;
    std::string asset, topology, rank;
    std::string pair_mode, rot_lut;
    // run/serve: whole-model devices available (--device-count N; --devices stays the device-file option of strix plan and of engines) and an explicit multi-device form (--placement).
    std::uint32_t device_count = 0;
    std::uint32_t concurrency = 0;      // --concurrency N: requests expected in flight (0: one)
    std::optional<std::uint64_t> placement_prompt_rows;
    std::string placement;
    bool pair = false;
    std::vector<std::string> pair_replicas{};
    // serve --pair: strix-router options given before `--` (strix/serve/router_options.hpp), e.g. --preset optimal.
    std::vector<std::string> router_args{};
    std::optional<std::uint64_t> prefix_intermediate_limit = {};
    // run/serve --vision FILE: the model's image projector file. Forwarded to the selected engine as its own
    // `--vision FILE` option (to strix-serve as the shell option); an engine without image input refuses it by name.
    std::string vision = {};
    // run -p / --prompt TEXT: convenience prompt flag forwarded to routes that accept text `--prompt TEXT`.
    std::string prompt = {};
    // serve --serve-config / --config FILE: effective config text when --print-serve-config is requested.
    std::string serve_config_effective = {};
    bool print_serve_config = false;
    profile::moe_expansion::Request moe_expansion{};
    std::string pull_profile;
    std::string store_profile;
    std::string store_dir;
    std::string catalog;
    ModelsAction models_action = ModelsAction::list;
    bool models_installed = false;
};

enum class Platform { linux_host, windows_host, macos_host, other };
enum class Status { ok, warn, fail, skip };
struct Check { std::string name; Status status; std::string detail; };

class DoctorProbes {
public:
    virtual ~DoctorProbes() = default;
    [[nodiscard]] virtual Platform platform() const = 0;
    [[nodiscard]] virtual Check os() const = 0;
    [[nodiscard]] virtual Check cpu() const = 0;
    [[nodiscard]] virtual Check ram() const = 0;
    [[nodiscard]] virtual Check runtime(std::string_view backend) const = 0;
    [[nodiscard]] virtual std::vector<std::string> architectures(std::string_view backend) const = 0;
    [[nodiscard]] virtual Check node(std::string_view name) const = 0;
    [[nodiscard]] virtual Check component(std::string_view name) const = 0;
    [[nodiscard]] virtual bool devices_declared() const { return false; }
};

struct Command {
    std::filesystem::path executable;
    std::vector<std::string> args;
    std::optional<profile::ModelPreset> preset = {};
    std::optional<profile::multi_device::Decision> placement = {};   // also set when a native --profile skips the preset
    std::string backend = {};   // the route's backend (hip | cuda)
    bool native_resolution = false;
    // --pair-mode the launcher resolved for a family whose engine does not read the option (strix-pair-mode/v1,
    // the receipt strix-serve writes for the same request). Unset when the engine or strix-serve resolves it.
    std::optional<serve::Json> pair_mode = {};
    model::LaunchKind launch_kind = model::LaunchKind::native;
};
using ExecutableExists = std::function<bool(const std::filesystem::path&)>;

[[nodiscard]] Request parse(const std::vector<std::string>& args);
[[nodiscard]] std::string doctor(const DoctorProbes&, const support::Matrix&, bool json);
[[nodiscard]] Command resolve(const Request&, const std::vector<model_registry::Entry>&,
                              const support::Matrix&, const DoctorProbes&, const std::filesystem::path& bin,
                              const ExecutableExists&, const model_description::ModelDescription* = nullptr);
int launch(const Request&, const std::vector<model_registry::Entry>&, const model_description::ModelDescription*,
           const std::filesystem::path& bin, const std::filesystem::path& data, const DoctorProbes&,
           const ExecutableExists&, std::ostream&);
[[nodiscard]] std::filesystem::path executable_directory();
[[nodiscard]] std::filesystem::path data_directory(const std::filesystem::path& bin);
int launch_native(const Request&, const model_registry::Entry&, const model_description::ModelDescription&,
                  const std::filesystem::path& data, std::ostream&);
[[nodiscard]] std::string command_line(const Command&);
int dispatch(const Request&, const std::filesystem::path& bin, const std::filesystem::path& data,
             const DoctorProbes&, const ExecutableExists&, std::ostream& out);
int dispatch_pull(const Request&, const std::filesystem::path& data, std::ostream& out,
                  const model_store::DownloadFn& downloader = {});
int main(const std::vector<std::string>& args);

} // namespace strix::cli
