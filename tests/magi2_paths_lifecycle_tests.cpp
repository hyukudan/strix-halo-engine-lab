#include "strix/models/magi2/magi2_model_paths.hpp"
#include "strix/models/magi2/magi2_staged_lifecycle.hpp"

#include <cassert>
#include <chrono>
#include <iostream>

using namespace strix::magi2;
namespace fs = std::filesystem;

static void env(const char* key, const std::string& value) {
#ifdef _WIN32
    int result = _putenv_s(key, value.c_str());
#else
    int result = value.empty() ? unsetenv(key) : setenv(key, value.c_str(), 1);
#endif
    if (result)
        throw std::runtime_error(key);
}

template<class Error, class F>
static std::string rejects(F action) {
    try {
        action();
    } catch (const Error& e) {
        return e.what();
    }
    throw std::runtime_error("Expected rejection");
}

static void paths() {
    using enum GenerationMode;
    for (auto key : {"STRIX_MAGI2_CONFIG_JSON", "STRIX_MAGI2_DIR", "STRIX_MAGI2_TEXT_ENCODER",
                     "STRIX_MAGI2_TURBO_VAED", "STRIX_MAGI2_EAR_VAE", "STRIX_MAGI2_WAN22_VAE"})
        env(key, "");
    auto missing = rejects<std::runtime_error>([] { resolve_model_paths(T2V); });
    for (auto key : {"magi2_dir", "text_encoder", "turbo_vaed", "ear_vae"})
        assert(missing.find(key) != std::string::npos);
    assert(missing.find("wan22_vae") == std::string::npos);

    auto file = fs::temp_directory_path() /
        ("ms4-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json");
    std::ofstream(file) << R"({"magi2_dir":"json","text_encoder":"my models\\text","ear_vae":"ear"})";
    env("STRIX_MAGI2_DIR", "env");
    env("STRIX_MAGI2_TEXT_ENCODER", "env");
    env("STRIX_MAGI2_TURBO_VAED", "video");
    env("STRIX_MAGI2_CONFIG_JSON", "missing.json");
    ModelPaths cli;
    cli.config_json = file;
    cli.magi2_dir = "cli";
    auto p = resolve_model_paths(T2V, cli);
    assert(p.magi2_dir == "cli" && p.text_encoder == R"(my models\text)");
    assert(p.turbo_vaed == "video" && p.ear_vae == "ear" && p.wan22_vae.empty());
    env("STRIX_MAGI2_CONFIG_JSON", file.string());
    assert(resolve_model_paths(T2V).magi2_dir == "json");
    for (auto mode : {I2V, R2V, I2I}) {
        auto error = rejects<std::runtime_error>([&] { resolve_model_paths(mode); });
        assert(error.find("wan22_vae") != std::string::npos);
    }
    env("STRIX_MAGI2_WAN22_VAE", "wan");
    assert(resolve_model_paths(T2I).wan22_vae.empty());
    assert(resolve_model_paths(I2I).wan22_vae == "wan");
    assert(resolve_model_paths(I2V).wan22_vae == "wan");
    assert(resolve_model_paths(R2V).wan22_vae == "wan");
    std::ofstream(file) << "{";
    rejects<std::runtime_error>([] { resolve_model_paths(T2V); });
    fs::remove(file);
    rejects<std::runtime_error>([] { resolve_model_paths(T2V); });
}

static void lifecycle() {
    using enum Stage;
    StagedLifecycle run(100);
    assert(run.stage() == Uninitialized && run.peak_committed_bytes() == 0);
    rejects<std::logic_error>([&] { run.transition(LoadDiT, 0, 0); });
    run.transition(TextEncode, 5, 65);
    rejects<std::logic_error>([&] { run.transition(TextEncode, 0, 0); });
    rejects<std::logic_error>([&] { run.transition(OptionalRefEncode, 0, 0); });
    run.transition(FreeTextEncoder, 8, 0);
    run.transition(OptionalRefEncode, 8, 20);
    run.transition(FreeRefEncoders, 10, 0);
    rejects<std::runtime_error>([&] { run.transition(LoadDiT, 10, 91); });
    rejects<std::runtime_error>([&] { run.transition(LoadDiT, 10, UINT64_MAX); });
    rejects<std::runtime_error>([&] { run.transition(LoadDiT, 101, 0); });
    assert(run.stage() == FreeRefEncoders && run.committed_bytes() == 10);
    assert(run.peak_committed_bytes() == 70);
    run.transition(LoadDiT, 10, 80);
    run.transition(Denoise, 90, 10);
    rejects<std::logic_error>([&] { run.transition(DecodeVideo, 5, 20); });
    run.transition(ReleaseDiTForDecode, 5, 0);
    run.transition(DecodeVideo, 5, 20);
    run.transition(DecodeAudio, 5, 15);
    run.transition(Complete, 0, 0);
    rejects<std::logic_error>([&] { run.transition(Uninitialized, 0, 0); });
    assert(run.stage() == Complete && run.committed_bytes() == 0);
    assert(run.peak_committed_bytes() == 100);
}

int main() {
    paths();
    lifecycle();
    std::cout << "MAGI-2 paths and lifecycle tests passed\n";
}
