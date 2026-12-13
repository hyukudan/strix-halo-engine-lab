#include "strix/serve/run.hpp"
#include "strix/serve/native_control_owner.hpp"
#include "strix/serve/native_loop_service.hpp"
#include "session_replay/legacy_reference.hpp"

#include <filesystem>
#include <set>
#include <fstream>
#include <sstream>

using namespace session_fixture;
namespace {
struct Counts { unsigned validated = 0, inspected = 0, created = 0, destroyed = 0, handled = 0; };
struct Service final : sv::SessionService {
    Counts& counts;
    FakeEngine engine{1};
    sv::GenerationQueue queue;
    sv::SessionRuntime owner;
    explicit Service(Counts& c) : counts(c), owner(queue, engine, engine.store, {}, runtime_hooks(engine)) { ++counts.created; }
    ~Service() override { ++counts.destroyed; }
    sv::SessionRuntime& runtime() override { return owner; }
    void handle(const sv::HttpRequest&, sv::HttpResponseWriter& w) override {
        ++counts.handled; w.send(200, "text/plain", "constructed", {});
    }
};
struct Follower final : sv::SessionService {
    Counts& counts;
    bool fail;
    Follower(Counts& c,bool throws):counts(c),fail(throws){++counts.created;}
    ~Follower() override {++counts.destroyed;}
    sv::ServiceRole role() const noexcept override {return sv::ServiceRole::follower;}
    int follow() override {++counts.handled;if(fail)throw std::runtime_error("peer failed");return 7;}
    sv::SessionRuntime& runtime() override {throw std::runtime_error("follower queried a generation runtime");}
    void configure_listener(sv::HttpServerConfig&) const override {throw std::runtime_error("follower configured a listener");}
    void handle(const sv::HttpRequest&,sv::HttpResponseWriter&) override {throw std::runtime_error("follower received HTTP");}
};
struct Invocation { int code; std::string out, error; };
Invocation invoke(std::vector<std::string> args, const sv::ServiceFactories& f, const sv::ServeShell& shell = {}) {
    std::vector<char*> pointers;
    for (auto& s : args) pointers.push_back(s.data());
    std::ostringstream out, error;
    const auto code = sv::run(static_cast<int>(pointers.size()), pointers.data(), f, out, error, shell);
    return {code, out.str(), error.str()};
}
void write(const std::filesystem::path& p, const std::string& text) { std::ofstream f(p); f << text; CHECK(bool(f)); }
}
int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        const std::string root = argv[1];
        sv::ServiceFactories production;sv::install_service_factories(production);
        {
            // Native-loop family through the shell: the family entry receives its program name and family arguments,
            // builds its request owner on the shared native control owner and serves exactly once through the scope.
            struct Seen { std::vector<std::string> argv; unsigned served = 0, shutdown = 0, stopped = 0, entries = 0; } seen;
            int mode = 0;  // 0 serve once, 1 return without serving (follower / check-only), 2 serve twice
            sv::ServiceFactories natives;
            natives.install("deepseek41", sv::native_entry_factory("strix-family-serve",
                [&](int family_argc, char** family_argv, const sv::ServiceFactory::ServeScoped* scoped) {
                    ++seen.entries;
                    seen.argv.assign(family_argv, family_argv + family_argc);
                    CHECK(family_argv[family_argc] == nullptr);
                    if (mode == 1) return 0;
                    CHECK(scoped != nullptr);
                    sv::GenerationQueue queue;
                    sv::SessionHooks hooks;
                    hooks.control_turn = [](sv::SessionRuntime&) {};
                    hooks.native_drained = [] { return true; };
                    sv::NativeControlOwner owner(queue, 4096, 2, {"FAMILY", true, true}, std::move(hooks));
                    CHECK(owner.engine().caps().owner_control && owner.engine().caps().max_batch == 2);
                    CHECK(owner.engine().caps().embed_rows && owner.engine().caps().temperature);
                    sv::NativeLoopService::Bindings b;
                    b.handle = [](const sv::HttpRequest&, sv::HttpResponseWriter& w) { w.send(200, "text/plain", "native", {}); };
                    b.configure = [](sv::HttpServerConfig& c) { c.max_connections = 7; };
                    b.shutdown = [&] { ++seen.shutdown; };
                    b.stopped = [&] { ++seen.stopped; };
                    sv::NativeLoopService service(owner.runtime(), std::move(b));
                    sv::serve_native_loop({}, service, scoped);
                    if (mode == 2) sv::serve_native_loop({}, service, scoped);
                    return 0;
                }, {}, strix::SampledAcceptance::coupled));
            sv::ServeShell shell;
            shell.serve = [&](const sv::HttpServerConfig& c, sv::HttpHandler, sv::SessionRuntime&) {
                CHECK(c.max_connections == 7);
                ++seen.served;
            };
            const std::vector<std::string> args{"serve","--registry-root",root,"--model","deepseek41","--","--rank","0"};
            const auto served = invoke(args, natives, shell);
            CHECK(served.code == 0);
            CHECK(seen.entries == 1 && seen.served == 1 && seen.shutdown == 1 && seen.stopped == 1);
            CHECK(seen.argv == std::vector<std::string>({"strix-family-serve", "--rank", "0"}));
            mode = 1; seen = {};
            CHECK(invoke(args, natives, shell).code == 0);
            CHECK(seen.entries == 1 && seen.served == 0);
            mode = 2; seen = {};
            CHECK(invoke(args, natives, shell).code != 0);
            CHECK(seen.served == 1);
        }
        {
            namespace profile = strix::profile;
            std::string expected_native_tier = "turbo";
            sv::ServiceFactories factories;
            factories.install("gemma4", {
                [&expected_native_tier](const sv::ServiceSelection& s) {
                    CHECK(profile::model_preset());
                    CHECK(s.arguments == std::vector<std::string>(
                        {"model.gguf", "--profile", expected_native_tier, "--print-effective-config"}));
                },
                [](const sv::ServiceSelection&, std::ostream&) {},
                [](const sv::ServiceSelection&) -> std::unique_ptr<sv::SessionService> {
                    throw std::logic_error("inspection constructed a service");
                },
                [](const sv::ServiceSelection&, std::ostream& out) -> std::optional<int> { out << "native config\n"; return 0; }});
            const auto result = invoke({"serve", "--registry-root", root, "--model", "gemma4", "--profile", "turbo",
                "--asset", "model.gguf", "--print-effective-config"}, factories);
            CHECK(result.code == 0 && result.out.find("\"profile\":\"turbo\"") != std::string::npos &&
                  result.out.ends_with("native config\n") && !profile::model_preset());
            const auto width = invoke({"serve", "--registry-root", root, "--model", "qwen4-35b-a3b",
                "--moe-topk", "16", "--profile", "quality", "--moe-norm-scale=eq4", "--concurrency", "4",
                "--print-effective-config"}, factories);
            CHECK(width.code == 0 && width.out.find("\"executed_k\":16") != std::string::npos &&
                  width.out.find("\"norm_scale\":\"eq4\"") != std::string::npos &&
                  width.out.find("\"loop\":") == std::string::npos);
            const auto native_width = invoke({"serve", "--registry-root", root, "--model", "qwen4-35b-a3b",
                "--moe-topk", "8", "--profile", "quality", "--moe-norm-scale=eq4", "--print-effective-config"}, factories);
            CHECK(native_width.code == 0 && native_width.out.find("\"executed_k\":8") != std::string::npos &&
                  native_width.out.find("\"norm_scale\":\"none\"") != std::string::npos &&
                  native_width.out.find("\"arithmetic_base\":\"exact\"") != std::string::npos &&
                  native_width.out.find("\"loop\":") == std::string::npos);
            const auto unsupported = invoke({"serve", "--registry-root", root, "--model", "glm5",
                "--moe-topk", "12", "--print-effective-config"}, factories);
            CHECK(unsupported.code != 0 && unsupported.error.find("--moe-topk") != std::string::npos);
            const auto host = invoke({"serve", "--registry-root", root, "--model", "qwen3.8-27b", "--profile=turbo",
                "--backend", "cuda", "--print-effective-config"}, factories);
            CHECK(host.code == 0 && host.out.find("\"policy\":\"fp8\"") != std::string::npos);
            sv::ServeShell shell;
            shell.launch = [](const sv::ServiceSelection& s, const sv::ServeShell::NativeRequest& request, std::ostream&) {
                CHECK(s.model.family == "glm5" && request.tier == profile::Name::standard);
                CHECK(request.asset == "model dir" && s.arguments == std::vector<std::string>({"--world", "2", "--rank", "1"}));
                return 9;
            };
            CHECK(invoke({"serve", "--registry-root", root, "--model", "glm5", "--profile", "exact",
                "--asset", "model dir", "--", "--world", "2", "--rank", "1"}, factories, shell).code == 9);
            // A family that serves CUDA in process keeps the CUDA preset run instead of the external launcher.
            sv::ServeShell no_launch;
            no_launch.launch = [](const sv::ServiceSelection&, const sv::ServeShell::NativeRequest&, std::ostream&) -> int {
                throw std::logic_error("in-process CUDA family sent to the external launcher");
            };
            const std::vector<std::string> cuda_args{"serve", "--registry-root", root, "--model", "gemma4", "--profile",
                "fast", "--backend", "cuda", "--asset", "model.gguf", "--print-effective-config"};
            CHECK(invoke(cuda_args, factories).code != 0);
            sv::ServiceFactories in_process;
            auto factory = *factories.find("gemma4");
            factory.serves_cuda = true;
            in_process.install("gemma4", std::move(factory));
            expected_native_tier = "fast";
            const auto cuda = invoke(cuda_args, in_process, no_launch);
            CHECK(cuda.code == 0 && cuda.out.ends_with("native config\n"));
        }
        {
            namespace profile = strix::profile;
            sv::ServiceFactories factories;
            std::optional<std::string_view> expected_tier;
            factories.install("qwen", {
                [&expected_tier](const sv::ServiceSelection& s) {
                    CHECK(!profile::model_preset());
                    CHECK(profile::native_profile_option(s.arguments) == expected_tier);
                    CHECK(s.arguments.front() == "model.gguf");
                    CHECK(s.arguments.back() == "--print-effective-config");
                },
                [](const sv::ServiceSelection&, std::ostream&) {},
                [](const sv::ServiceSelection&) -> std::unique_ptr<sv::SessionService> {
                    throw std::logic_error("inspection constructed a service");
                },
                [](const sv::ServiceSelection&, std::ostream& out) -> std::optional<int> { out << "native config\n"; return 0; }});
            profile::PresetScope inherited;
            const std::vector<std::string> args{"serve", "--registry-root", root, "--model", "qwen3.8-flash-next",
                "--asset", "model.gguf", "--print-effective-config"};
            CHECK(invoke(args, factories).out == "native config\n");
            expected_tier = "exact";
            auto exact = args;
            exact.emplace_back("--profile=exact");
            CHECK(invoke(exact, factories).out == "native config\n");
            CHECK(profile::model_preset());
        }
        {   // engine table: unknown key installs nothing; each built key installs the rows install_service_factories does
            sv::ServiceFactories none;
            CHECK(!sv::install_serve_engine("no-such-engine", none) && !sv::install_serve_engine("", none));
            CHECK(!none.find("gemma4") && !none.find("minimax") && !none.find("hy4_flash") && !none.find("qwen"));
            std::set<std::string> keys;
            for (const auto& engine : sv::built_serve_engines()) {
                CHECK(engine.key && engine.install && keys.insert(engine.key).second);
                sv::ServiceFactories one;
                CHECK(sv::install_serve_engine(engine.key, one));
                CHECK(one.find(engine.key) && production.find(engine.key));  // the engine key is its registry family
            }
        }
#ifdef STRIX_EXPECT_GEMMA4_SERVICE
        CHECK(production.find("gemma4"));
        CHECK(invoke({"serve","--registry-root",root,"--model","gemma4","--inspect"},production).out.find("built")!=std::string::npos);
        CHECK(invoke({"serve","--registry-root",root,"--model","gemma4","--","--help"},production).code==0);
#else
        CHECK(!production.find("gemma4"));
        CHECK(invoke({"serve","--registry-root",root,"--model","gemma4"},production).code==3);
#endif
#ifdef STRIX_EXPECT_MINIMAX_SERVICE
        CHECK(production.find("minimax"));
        CHECK(invoke({"serve","--registry-root",root,"--model","minimax","--inspect"},production).out.find("built")!=std::string::npos);
        CHECK(invoke({"serve","--registry-root",root,"--model","minimax","--","--help"},production).code==0);
#else
        CHECK(!production.find("minimax"));
        CHECK(invoke({"serve","--registry-root",root,"--model","minimax"},production).code==3);
#endif
        // Native-loop families (DS41 pair, GLM pair): the family binary's entry is the shell's engine row.
#ifdef STRIX_EXPECT_DS41_SERVICE
        CHECK(production.find("deepseek41"));
        CHECK(invoke({"serve","--registry-root",root,"--model","deepseek41","--inspect"},production).out.find("built")!=std::string::npos);
#else
        CHECK(!production.find("deepseek41"));
#endif
#ifdef STRIX_EXPECT_GLM5_SERVICE
        CHECK(production.find("glm5"));
        CHECK(invoke({"serve","--registry-root",root,"--model","glm5","--inspect"},production).out.find("built")!=std::string::npos);
#else
        CHECK(!production.find("glm5"));
#endif
        {
            Counts follower_counts;bool fail=false;
            sv::ServiceFactories peers;
            peers.install("minimax",{[](const sv::ServiceSelection&){},[](const sv::ServiceSelection&,std::ostream&){},
                [&](const sv::ServiceSelection&){return std::make_unique<Follower>(follower_counts,fail);}, {}});
            sv::ServeShell forbidden;
            forbidden.serve=[](const sv::HttpServerConfig&,sv::HttpHandler,sv::SessionRuntime&){throw std::runtime_error("follower entered HTTP shell");};
            const std::vector<std::string> args{"serve","--registry-root",root,"--model","minimax"};
            CHECK(invoke(args,peers,forbidden).code==7);
            CHECK(follower_counts.created==1 && follower_counts.destroyed==1 && follower_counts.handled==1);
            fail=true;const auto result=invoke(args,peers,forbidden);
            CHECK(result.code==2 && result.error.find("peer failed")!=std::string::npos);
            CHECK(follower_counts.created==2 && follower_counts.destroyed==2 && follower_counts.handled==2);
        }
        Counts c;
        sv::ServiceFactories factories;
        std::vector<std::string> forwarded;
        factories.install("gemma4", {
            [&](const sv::ServiceSelection& s) { ++c.validated; CHECK(s.description.find("dims.hidden")); forwarded = s.arguments; },
            [&](const sv::ServiceSelection&, std::ostream& out) { ++c.inspected; out << "family read-only\n"; },
            [&](const sv::ServiceSelection&) { return std::make_unique<Service>(c); }, {}});
        CHECK(invoke({"serve", "--help", "--registry", "absent"}, factories).code == 0);
        CHECK(c.created == 0 && c.validated == 0);
        auto listing = invoke({"serve", "--registry-root", root, "--list-models"}, factories);
        CHECK(listing.code == 0 && listing.out.find("gemma4\tbuilt") != std::string::npos && c.created == 0);
        CHECK(invoke({"serve", "--registry-root", root, "--model", "gemma4", "--inspect"}, factories).code == 0);
        CHECK(c.validated == 0 && c.inspected == 0);
        CHECK(invoke({"serve", "--registry-root", root, "--model", "gemma4", "--family-inspect"}, factories).code == 0);
        CHECK(c.created == 0 && c.inspected == 1);
        sv::ServeShell shell;
        shell.serve = [&](const sv::HttpServerConfig& config, sv::HttpHandler handler, sv::SessionRuntime& runtime) {
            CHECK(config.port == 0 && config.bind_address == "127.0.0.1" && c.destroyed == 0);
            Writer writer; handler({}, writer); CHECK(writer.status == 200 && writer.body == "constructed");
            CHECK(runtime.capabilities().max_slots == 1);
        };
        CHECK(invoke({"serve", "--registry-root", root, "--model", "gemma4", "--port", "0",
            "--family-option", "a b", "", "--", "--model", "kept"}, factories, shell).code == 0);
        CHECK(forwarded == std::vector<std::string>({"--family-option", "a b", "", "--model", "kept"}));
        CHECK(c.created == 1 && c.destroyed == 1 && c.handled == 1);
        shell.serve = [](const sv::HttpServerConfig&, sv::HttpHandler, sv::SessionRuntime&) { throw std::runtime_error("shell failure"); };
        CHECK(invoke({"serve", "--registry-root", root, "--model", "gemma4"}, factories, shell).code == 2);
        CHECK(c.created == 2 && c.destroyed == 2);
        auto unknown = invoke({"serve", "--registry-root", root, "--model", "absent"}, factories);
        CHECK(unknown.code == 2 && unknown.error.find("unknown") != std::string::npos);
        auto unbuilt = invoke({"serve", "--registry-root", root, "--model", "minimax"}, factories);
        CHECK(unbuilt.code == 3 && unbuilt.error.find("known family") != std::string::npos);
        CHECK(invoke({"serve", "--registry-root", root, "--model", "nemotron_3_5_bolt_e4b", "--inspect"}, factories).code == 0);
        CHECK(invoke({"serve", "--registry-root", root, "--model", "nemotron-3.5-bolt-e4b", "--inspect"}, factories).code == 0);
        CHECK(invoke({"serve", "--registry-root", root, "--model", "gemma4", "--port", "2x"}, factories).code == 2);
        // All generated registry fixtures stay in the authorized build tree.
        namespace fs = std::filesystem;
        const fs::path temp = fs::current_path() / "registry-fixture";
        fs::create_directories(temp);
        const auto row = [](const std::string& id, const std::string& name) {
            return "\n[models." + id + "]\nname='" + name + "'\nfamily='fixture'\ndescription='" + name + ".toml'\n";
        };
        write(temp / "a.toml", "schema='strix-model/v1'\nname='a'\n");
        write(temp / "b.toml", "schema='strix-model/v1'\nname='b'\n");
        write(temp / "registry.toml", "schema='strix-registry/v1'\n" + row("a", "a") + row("b", "b"));
        const std::vector<std::string> base{"serve", "--registry-root", temp.string(), "--registry", "registry.toml", "--model", "fixture"};
        CHECK(invoke(base, factories).error.find("ambiguous") != std::string::npos);
        auto args = base; args.insert(args.end(), {"--description", "a.toml", "--inspect"});
        CHECK(invoke(args, factories).code == 0);
        write(temp / "a.toml", "schema='strix-model/v1'\nname='wrong'\n");
        CHECK(invoke(args, factories).error.find("schema/name") != std::string::npos);
        write(temp / "a.toml", "schema='invalid'\nname='a'\n"); CHECK(invoke(args, factories).code == 2);
        write(temp / "registry.toml", "schema='invalid'\n"); CHECK(invoke(args, factories).code == 2);
        write(temp / "registry.toml", "schema='strix-registry/v1'\n[models.a]\nname='a'\nfamily=7\ndescription='a.toml'\n");
        CHECK(invoke(args, factories).code == 2);
        CHECK(c.created == 2);
        bool duplicate = false;
        try { factories.install("gemma4", {[](const sv::ServiceSelection&) {}, [](const sv::ServiceSelection&, std::ostream&) {},
            [](const sv::ServiceSelection&) -> std::unique_ptr<sv::SessionService> { return {}; }, {}}); }
        catch (const std::invalid_argument&) { duplicate = true; }
        CHECK(duplicate);
        sv::ServiceFactories empty_service;
        empty_service.install("gemma4", {[](const sv::ServiceSelection&) {}, [](const sv::ServiceSelection&, std::ostream&) {},
            [](const sv::ServiceSelection&) -> std::unique_ptr<sv::SessionService> { return {}; }, {}});
        CHECK(invoke({"serve", "--registry-root", root, "--model", "gemma4"}, empty_service).error.find("no service") != std::string::npos);
        sv::ServiceFactories invalid_deployment;
        invalid_deployment.install("gemma4", {[](const sv::ServiceSelection&) { throw std::invalid_argument("deployment refused"); },
            [](const sv::ServiceSelection&, std::ostream&) {},
            [&](const sv::ServiceSelection&) { return std::make_unique<Service>(c); }, {}});
        CHECK(invoke({"serve", "--registry-root", root, "--model", "gemma4"}, invalid_deployment).code == 2);
        CHECK(c.created == 2);
        std::cout << "session registry checks passed\n"; return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
