#pragma once

#include "strix/model_registry.hpp"
#include "strix/profile/model_preset.hpp"
#include "strix/serve/session_runtime.hpp"
#include "strix/token_sampling.hpp"

#include <cstddef>
#include <iosfwd>
#include <map>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace strix::serve {
struct ServicePreparation { virtual ~ServicePreparation() = default; };
struct ServiceSelection {
    model_registry::Entry model;
    model_description::ModelDescription description;
    std::string root;
    // Family arguments only, in original order, with empty arguments intact.
    std::vector<std::string> arguments;
    mutable std::shared_ptr<const ServicePreparation> preparation = {};
    TokenSamplerOptions sampler_options{};
    // The backend the shell selected: `hip` or `cuda` from --backend before `--` (or the model's local launch
    // default), empty when none was given. The shell consumes that option, so an adapter that serves more than one
    // backend in process reads its selection here; a family --backend after `--` must agree with it.
    std::string backend = {};
};
// An adapter owns its assets, engine, store, queue, runtime and production
// handler. Members must be ordered so assets outlive their users. No main()
// or alternate queue-owner-loop callback belongs in this interface.
enum class ServiceRole { leader, follower };
class SessionService {
public:
    virtual ~SessionService() = default;
    virtual ServiceRole role() const noexcept { return ServiceRole::leader; }
    // Only the explicit follower role uses this synchronous protocol lifecycle.
    // It never binds a listener or starts a generation queue owner.
    virtual int follow() { throw std::logic_error("service has no follower protocol"); }
    // Paired startup/check/session CLI may finish before either rank serves.
    // Native setup has already completed through create(); this returns its
    // cached CLI/check-only result, never an alternate generation owner.
    virtual std::optional<int> startup() { return {}; }
    virtual SessionRuntime& runtime() = 0;
    // Called after bind, before owner startup; port is the actual bound port.
    virtual void listening(const HttpServerConfig&, std::uint16_t) {}
    // Wake family control tasks before HTTP drains and service destruction.
    virtual void shutdown() noexcept {}
    virtual void failed() noexcept { shutdown(); }
    virtual void stopped() {}
    virtual bool stop_requested() const noexcept { return false; }
    virtual void handle(const HttpRequest&, HttpResponseWriter&) = 0;
    virtual void configure_listener(HttpServerConfig&) const {}
};
struct ServiceFactory {
    // Family schema/deployment/CLI validation, before construction/device work.
    std::function<void(const ServiceSelection&)> validate;
    std::function<void(const ServiceSelection&, std::ostream&)> inspect;
    std::function<std::unique_ptr<SessionService>(const ServiceSelection&)> create;
    // Optional family help/config/deployment inspection exit. Runs after
    // validation and before service construction, with no owner thread.
    std::function<std::optional<int>(const ServiceSelection&, std::ostream&)> early_exit = {};
    // A native setup scope can lend its service to the shell synchronously.
    // The shell runs the runtime on the setup thread before returning the loan.
    using ServeScoped = std::function<void(SessionService&)>;
    std::function<int(const ServiceSelection&, const ServeScoped&)> create_scoped = {};
    std::string_view asset_option = {}; // Empty for an adapter taking a positional asset.
    // True when the family serves the CUDA backend in process; otherwise a CUDA preset launch goes to the
    // external backend launcher of the shell.
    bool serves_cuda = false;
    // True when the family executes a native two-rank tensor/layer pair in process (e.g. MiniMax TP2).
    bool serves_tensor_pair = false;
    SampledAcceptance sampling_default = SampledAcceptance::rejection;
};
class ServiceFactories {
public:
    void install(std::string family, ServiceFactory);
    [[nodiscard]] const ServiceFactory* find(const std::string& family) const;
private:
    std::map<std::string, ServiceFactory> factories_;
};
// Engine table: one row per adapter the build enables. The rows come from the generated serve_engines.inc
// (CMake: strix_serve_register_engine), so no static initialiser can be dropped by the linker and the shell
// names no model. Each adapter's install function registers its registry families.
struct ServeEngine {
    const char* key;
    void (*install)(ServiceFactories&);
};
[[nodiscard]] std::span<const ServeEngine> built_serve_engines() noexcept;
// Installs the engine built under `key`; false when this build does not contain it.
bool install_serve_engine(std::string_view key, ServiceFactories&);
// Called explicitly by run(): installs every engine in the table.
void install_service_factories(ServiceFactories&);
// Shared listener lifecycle. Native adapters with thread-local device state
// select owner_on_caller so setup, runtime and destruction use the same thread.
void serve_session(const HttpServerConfig&, SessionService&, bool owner_on_caller);

struct ServeShell {
    // Test seam around listen/serve only; construction/ownership/cleanup still
    // execute in run(). Empty selects the production HttpServer shell.
    std::function<void(const HttpServerConfig&, HttpHandler, SessionRuntime&)> serve;
    struct NativeRequest {
        std::optional<profile::Name> tier;
        std::string backend, asset, bind, port;
        std::string topology, rank;
        bool print = false, native_profile = false, all_on = false;
        std::string all_on_band;
        std::string loop;                          // --loop off|N|auto (strix/profile/loop.hpp, same as the launcher)
        std::string loop_exit;                     // --loop-exit off|on (strix/profile/loop.hpp, same as the launcher)
        bool pair = false;
        std::vector<std::string> pair_replicas{};
        profile::multi_device::Query placement;   // --device-count N / --placement FORM (tier set by the resolver)
        std::optional<std::uint64_t> prefix_intermediate_limit = {};
        std::string vision = {};                   // --vision FILE: the engine's image projector file
        profile::moe_expansion::Request moe_expansion{};
    };
    std::string registry_root = ".";
    std::function<int(const ServiceSelection&, const NativeRequest&, std::ostream&)> launch;
};
int run(int argc, char** argv);
int run(int argc, char** argv, const ServiceFactories&, std::ostream& out,
        std::ostream& error, const ServeShell& shell = {});
} // namespace strix::serve
