#include "qwen/session_service.hpp"

#include "hip_decode_options.hpp"
#include "session_replay/legacy_reference.hpp"
#include "strix/serve/api.hpp"
#include "strix/serve/bpe_tokenizer.hpp"
#include "strix/serve/request_fields.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace {
namespace cli = strix::decode_cli;
namespace qwen = strix::qwen;
using namespace session_fixture;

struct Invocation {
    int code;
    std::string out, error;
};

Invocation invoke(std::vector<std::string> args, const sv::ServiceFactories& factories,
                  const sv::ServeShell& shell = {}) {
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    std::ostringstream out, error;
    const auto result = sv::run(static_cast<int>(argv.size()), argv.data(), factories, out, error, shell);
    return {result, out.str(), error.str()};
}

cli::Options legacy_options(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    return cli::parse_options(static_cast<int>(argv.size()), argv.data(), true, {}, cli::DecodeAssets::defer);
}

void check_http_capabilities() {
    const auto tokenizer = sv::BpeTokenizer::from_parts({"A", "<|endoftext|>"}, {1, 3}, {}, "qwen35");
    for (const bool enabled : {false, true}) {
        sv::GenerationQueue queue;
        sv::ApiConfig config;
        config.engine_logprobs = enabled;
        config.engine_constraints = enabled;
        config.sampling_policy = enabled ? "sample" : "reject";
        qwen::bind_http_session_support(config, enabled);
        sv::ApiService api(config, tokenizer, queue, 128, enabled);
        sv::HttpRequest request;
        request.method = "GET";
        request.path = "/v1/capabilities";
        Writer capabilities;
        api.handle(request, capabilities);
        CHECK(capabilities.status == 200);
        const auto document = sv::parse_json(capabilities.body);
        CHECK(document.find("stream")->find("sse")->as_bool());
        CHECK(document.find("cancellation")->find("client_disconnect")->as_bool());
        CHECK(document.find("sampling")->find("sample")->as_bool() == enabled);
        CHECK(document.find("logprobs")->as_bool() == enabled);
        CHECK(document.find("json_schema")->as_bool() == enabled);
        CHECK(document.find("function_tools")->as_bool());
        CHECK(document.find("session_resume")->as_bool() == enabled);

        if (!enabled) {
            request.method = "POST";
            request.path = "/v1/chat/completions";
            request.body = R"({"session":"parked"})";
            Writer response;
            api.handle(request, response);
            CHECK(response.status == 400);
            CHECK(response.body.find("named session resume is disabled") != std::string::npos);
            CHECK(queue.snapshot().queued == 0);
        }
    }
    sv::GenerationQueue queue;
    sv::ApiConfig config;
    config.sampling_policy="sample";
    config.prepare_chat=[](const sv::Json&) { sv::ApiChatPrompt prompt; prompt.tokens={0}; return prompt; };
    qwen::bind_http_session_support(config, false, true);
    unsigned ordinary_turns=0;
    config.prepare_job=[&](const sv::HttpRequest&,const sv::Json&,sv::GenerationJob& job) {
        CHECK(job.session.empty() && job.session_id.empty() && job.cache_conversation=="parked");
        CHECK(!job.prompt.empty() && job.sampling.temperature>0.0);
        ++ordinary_turns;
        throw sv::RequestFieldError("fixture", "ordinary turn observed");
    };
    sv::ApiService api(config,tokenizer,queue,128,true);
    sv::HttpRequest caps;
    caps.method="GET"; caps.path="/v1/capabilities";
    Writer advertised;
    api.handle(caps,advertised);
    const auto document=sv::parse_json(advertised.body);
    CHECK(document.find("session_resume")->as_bool());
    CHECK(document.find("session_resume_mode")->as_string()=="full-history-prefix");
    sv::HttpRequest chat;
    chat.method="POST"; chat.path="/v1/chat/completions";
    chat.body=R"({"messages":[{"role":"user","content":"A"}],"max_tokens":1,"session":"parked","temperature":0.7})";
    Writer valid;
    api.handle(chat,valid);
    CHECK(ordinary_turns==1 && valid.body.find("ordinary turn observed")!=std::string::npos);
    chat.body=R"({"messages":[{"role":"user","content":"A"}],"max_tokens":1,"session":"bad/id"})";
    Writer invalid;
    api.handle(chat,invalid);
    CHECK(ordinary_turns==1 && invalid.status==400 && invalid.body.find("invalid session id")!=std::string::npos);
}

class NativeFixture final : public sv::SessionService {
public:
    explicit NativeFixture(bool& stopped) : stopped_(stopped) {}
    sv::SessionRuntime& runtime() override { return runtime_; }
    void stopped() override { stopped_ = true; }
    void handle(const sv::HttpRequest&, sv::HttpResponseWriter& writer) override {
        writer.send(200, "text/plain", "native fixture", {});
    }
private:
    bool& stopped_;
    FakeEngine engine_{1};
    sv::GenerationQueue queue_;
    sv::SessionRuntime runtime_{queue_, engine_, engine_.store, {}, runtime_hooks(engine_)};
};

void check_factory(const std::string& root) {
    sv::ServiceFactories production;
    sv::install_service_factories(production);
#ifdef STRIX_EXPECT_QWEN_SERVICE
    CHECK(production.find("qwen"));
#else
    CHECK(!production.find("qwen"));
#endif
    CHECK(!production.find("qwen35"));

    sv::ServiceFactories factories;
    unsigned launched = 0;
    bool stopped = false;
    std::string launched_options;
    const auto launch = [&](const std::vector<std::string>& args, const sv::ServiceFactory::ServeScoped& serve) {
        ++launched;
        CHECK(args.back() == "--http-serve");
        launched_options = qwen::inspect_http_options(legacy_options(args)).dump();
        NativeFixture service(stopped);
        serve(service);
        CHECK(stopped);
        return 0;
    };
    qwen::install_session_service(factories, launch);
    CHECK(factories.find("qwen"));
    bool duplicate = false;
    try { qwen::install_session_service(factories, launch); }
    catch (const std::invalid_argument& error) { duplicate = std::string_view(error.what()) == "duplicate service factory"; }
    CHECK(duplicate);

    const std::vector<std::string> select{"strix-serve", "--registry-root", root, "--model", "qwen", "--port", "0"};
    const auto bundle = (std::filesystem::path(root) / "recipes/qwen-distill-g-yarn.mtp-bundle.json").string();
    std::vector<std::string> family{"fixture-missing.gguf"};
    for (unsigned id = 1; id <= 17; ++id) family.push_back(std::to_string(id));
    family.insert(family.end(), {"--generate", "8", "--context", "8192", "--mtp-bundle", bundle});
    CHECK(!std::filesystem::exists(family.front()));

    const std::vector<std::vector<std::string>> cases{
        {},
        {"--http-batch", "0", "--http-sampling", "reject", "--http-logprobs", "off"},
        {"--http-batch", "2", "--http-sampling", "sample",
         "--http-constraints", "off", "--http-default-max-tokens", "24"},
        {"--http-batch", "2", "--http-slot-build", "admission"}};
    for (const auto& extra : cases) {
        auto legacy = family;
        legacy.insert(legacy.begin(), "strix-hip-decode-token");
        legacy.emplace_back("--http-serve");
        legacy.insert(legacy.end(), extra.begin(), extra.end());
        const auto resolved = legacy_options(legacy);
        CHECK(resolved.http_build_slots_at_admission ==
              (std::find(extra.begin(), extra.end(), "admission") != extra.end()));
        const auto expected = qwen::inspect_http_options(resolved);
        auto inspect = select;
        inspect.insert(inspect.end(), {"--family-inspect", "--"});
        inspect.insert(inspect.end(), family.begin(), family.end());
        inspect.insert(inspect.end(), extra.begin(), extra.end());
        const auto result = invoke(inspect, factories);
        if (result.code != 0) throw std::runtime_error(result.error);
        CHECK(result.out == expected.dump() + "\n");
        CHECK(result.out.find("pending startup") != std::string::npos);
    }
    CHECK(launched == 0);

    auto start = select;
    start.push_back("--");
    start.insert(start.end(), family.begin(), family.end());
    // The serial route samples too (shared HIP sampling controls): --http-batch 0 --http-sampling sample now
    // resolves at inspection instead of being refused before launch.
    auto serial_sampling = select;
    serial_sampling.insert(serial_sampling.end(), {"--family-inspect", "--"});
    serial_sampling.insert(serial_sampling.end(), family.begin(), family.end());
    serial_sampling.insert(serial_sampling.end(), {"--http-batch", "0", "--http-sampling", "sample"});
    const auto serial = invoke(serial_sampling, factories);
    CHECK(serial.code == 0 && serial.out.find("pending startup") != std::string::npos);
    CHECK(launched == 0);

    sv::ServeShell shell;
    shell.serve = [&](const sv::HttpServerConfig& config, sv::HttpHandler handler, sv::SessionRuntime& runtime) {
        CHECK(config.port == 0 && !stopped);
        CHECK(runtime.capabilities().max_slots == 1);
        Writer writer;
        handler({}, writer);
        CHECK(writer.status == 200 && writer.body == "native fixture");
    };
    const auto started = invoke(start, factories, shell);
    if (started.code != 0) throw std::runtime_error(started.error);
    CHECK(launched == 1 && stopped);
    auto legacy = family;
    legacy.insert(legacy.begin(), "strix-hip-decode-token");
    legacy.push_back("--http-serve");
    CHECK(launched_options == qwen::inspect_http_options(legacy_options(legacy)).dump());
}
// The front as the user runs it (`strix-serve --model qwen3.8-flash-next --profile fast --asset MODEL.gguf ...`): the
// expanded native argv resolves the registry drafter beside the model and keeps MTP on with --http-batch 8.
// A header-only GGUF v3 (no tensors) declaring the drafter-target identity keys discovery reads.
void write_target_gguf(const std::filesystem::path& path, std::uint32_t layers, std::uint32_t hidden = 2560U) {
    std::ofstream f(path, std::ios::binary);
    const auto u32 = [&](std::uint32_t v) { f.write(reinterpret_cast<const char*>(&v), sizeof v); };
    const auto u64 = [&](std::uint64_t v) { f.write(reinterpret_cast<const char*>(&v), sizeof v); };
    const auto str = [&](const std::string& v) { u64(v.size()); f.write(v.data(), static_cast<std::streamsize>(v.size())); };
    f.write("GGUF", 4);
    u32(3);
    u64(0);
    u64(3);
    str("general.architecture");
    u32(8);
    str("qwen4exp");
    str("qwen4exp.block_count");
    u32(4);
    u32(layers);
    str("qwen4exp.embedding_length");
    u32(4);
    u32(hidden);
    const auto end = static_cast<std::uint64_t>(f.tellp());
    for (auto pad = (32U - end % 32U) % 32U; pad != 0; --pad) f.put(char{0});
}
void check_discovered_drafter(const std::string& root) {
    const auto dir = std::filesystem::temp_directory_path() / "strix-serve-discovered-drafter";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir / "MTP");
    const auto model = dir / "model.gguf";
    write_target_gguf(model, 48);
    const auto sidecar = dir / "MTP" / "mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf";
    { std::ofstream file(sidecar, std::ios::binary); file << "x"; }
    std::filesystem::resize_file(sidecar, 2786568256ULL);
    const auto ids = dir / "cal.ids";
    { std::ofstream file(ids); for (unsigned id = 1; id <= 64; ++id) file << id << " "; }
    sv::ServiceFactories factories;
    std::vector<std::string> expanded;
    bool stopped = false;
    const auto launch = [&](const std::vector<std::string>& args, const sv::ServiceFactory::ServeScoped& serve) {
        expanded = args;
        NativeFixture service(stopped);
        serve(service);
        return 0;
    };
    qwen::install_session_service(factories, launch);
    const std::vector<std::string> start{"strix-serve", "--registry-root", root, "--model", "qwen3.8-flash-next",
        "--profile", "fast", "--asset", model.string(), "--port", "0", "--", "--prompt-ids", ids.string(),
        "--generate", "64", "--http-batch", "8"};
    sv::ServeShell shell;
    shell.serve = [&](const sv::HttpServerConfig&, sv::HttpHandler, sv::SessionRuntime&) {};
    const auto started = invoke(start, factories, shell);
    std::cerr << "expanded argv:";
    for (const auto& a : expanded) std::cerr << " " << a;
    std::cerr << "\nrc=" << started.code << " " << started.error << "\n";
    CHECK(!expanded.empty());
    const auto options = legacy_options(expanded);
    CHECK(options.http_serve && options.mtp.enabled && options.mtp_native_bundle &&
          options.supplied_options.contains("--http-batch"));
    CHECK(options.mtp.sidecar == sidecar.string());
    // A model of another identity (layer count) never binds the draft placed beside it.
    write_target_gguf(model, 64);
    expanded.clear();
    (void)invoke(start, factories, shell);
    CHECK(expanded.empty() || legacy_options(expanded).mtp.sidecar != sidecar.string());
    // Exercise the documented Qwen4 startup through the shell, native family
    // validation and drafter discovery. The sparse file stands in for the pin
    // during deferred inspection only.
    write_target_gguf(model, 40U, 2048U);
    const auto& draft = strix::mtp_qwen4_draft_profile;
    const auto pinned = dir / "MTP" / draft.logical_name;
    { std::ofstream file(pinned, std::ios::binary); file << "x"; }
    std::filesystem::resize_file(pinned, draft.sidecar_bytes);
    const std::vector<std::string> startup{"strix-serve", "--registry-root", root, "--model", "qwen4-35b-a3b",
        "--backend", "hip", "--profile", "exact", "--asset", model.string(), "--moe-topk", "12",
        "--moe-norm-scale", "eq4", "--port", "0", "--", "--prompt-ids", ids.string(), "--generate", "64",
        "--http-batch", "4"};
    expanded.clear();
    const auto result = invoke(startup, factories, shell);
    if (result.code != 0) throw std::runtime_error(result.error);
    CHECK(!expanded.empty());
    auto served = legacy_options(expanded);
    cli::bind_moe_expansion(served, strix::ModelContract::qwen4_35b_a3b());
    const auto config = qwen::inspect_http_options(served);
    const auto* width = config.find("moe_expansion");
    CHECK(served.http_serve && served.http_batch == 4U && served.mtp.enabled && served.mtp_native_bundle &&
          served.mtp.sidecar == pinned.string() && served.mtp.window_expert_union && served.mtp.window_prefix &&
          width && width->find("executed_k")->dump() == "12" && width->find("norm_scale")->as_string() == "eq4" &&
          width->find("draft")->as_bool() && width->find("draft_top_k")->dump() == "8");
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
}
// The documented serving quick start (docs/models/qwen3.8/README.md): calibration ids, a bundle and a long
// context, with no --mtp pins, no golden flags and no --known-prefix-* flags, resolves the tiled MTP route.
void check_quick_start(const std::string& root) {
    const auto dir = std::filesystem::temp_directory_path() / "strix-serve-quick-start";
    std::filesystem::create_directories(dir);
    const auto ids = dir / "calibration.ids";
    {
        std::ofstream file(ids);
        for (unsigned id = 1; id <= 17; ++id) file << id << (id == 17 ? "\n" : " ");
    }
    const auto bundle = (std::filesystem::path(root) / "recipes/qwen-distill-g-yarn.mtp-bundle.json").string();
    for (const char* context : {"8192", "36864"}) {
        auto options = legacy_options({"strix-hip-decode-token", "fixture-missing.gguf", "--prompt-ids", ids.string(),
            "--generate", "64", "--context", context, "--mtp-bundle", bundle, "--http-serve"});
        CHECK(options.http_serve && options.mtp.enabled && options.mtp_native_bundle && options.mtp.golden.empty() &&
              !options.known_prefix_window);
        CHECK(!options.http_batch_explicit && options.http_batch_cap == 0U);
        // The head is the loaded model's capability (bound at load, before admission): the documented model's Q8 head
        // with wave8 row prefetch attaches greedy rows, so the automatic capacity is the cohort.
        auto kquant = options;
        options.virtual_q8_lm_head = options.prefetch_q8_lm_head = true;
        CHECK(strix::decode_cli::admit_http_batch_slots(options, 16U, false) == 16U);
        CHECK(strix::decode_cli::serve_route_cohort(options));
        // A K-quant head is a cohort as well: its members select per row from their own logits (pi-servud).
        CHECK(strix::decode_cli::admit_http_batch_slots(kquant, 16U, false) == 16U);
        CHECK(kquant.http_slot_reason != strix::spec::mtp_cohort_verify_decline);
    }
    // The bare command (no calibration prompt, no --generate) synthesizes a deterministic
    // in-vocab calibration sequence automatically instead of requiring a manual calibration.ids.
    const auto auto_a = legacy_options({"strix-hip-decode-token", "fixture-missing.gguf", "--mtp-bundle", bundle, "--http-serve"});
    const auto auto_b = legacy_options({"strix-hip-decode-token", "fixture-missing.gguf", "--mtp-bundle", bundle, "--http-serve"});
    CHECK(auto_a.http_serve && auto_a.mtp.enabled && auto_a.http_auto_calibration);
    CHECK(auto_a.tokens.size() == strix::decode_cli::mtp_calibration_rows(auto_a) + 1U);
    CHECK(auto_a.tokens == auto_b.tokens);
    CHECK(auto_a.generate_tokens == 1U);
    for (const auto id : auto_a.tokens) CHECK(id >= 1U && id <= 127U);
    // Explicit --prompt-ids keeps its exact tokens and disables auto-calibration; too-short files still refuse.
    const auto explicit_cal = legacy_options({"strix-hip-decode-token", "fixture-missing.gguf", "--prompt-ids", ids.string(),
        "--generate", "64", "--mtp-bundle", bundle, "--http-serve"});
    CHECK(!explicit_cal.http_auto_calibration && explicit_cal.tokens.size() == 17U && explicit_cal.tokens.front() == 1U &&
          explicit_cal.tokens.back() == 17U && explicit_cal.generate_tokens == 64U);
    const auto short_ids = dir / "short.ids";
    { std::ofstream file(short_ids); file << "1 2 3 4 5\n"; }
    bool short_refused = false;
    try { (void)legacy_options({"strix-hip-decode-token", "fixture-missing.gguf", "--prompt-ids", short_ids.string(),
        "--generate", "64", "--mtp-bundle", bundle, "--http-serve"}); }
    catch (const std::exception&) { short_refused = true; }
    CHECK(short_refused);
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
}
} // namespace

int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        check_factory(argv[1]);
        check_http_capabilities();
        check_discovered_drafter(argv[1]);
        check_quick_start(argv[1]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
