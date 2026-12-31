#include "magi2_vae_fixtures.hpp"
#include "strix/models/magi2/magi2_vae_stage.hpp"

#include <cassert>
#include <chrono>
#include <optional>

using namespace strix::magi2;
namespace fs = std::filesystem;

struct Recorder {
    std::optional<VaeCodec> live;
    std::string log;
    char fail{};

    void load(const VaeAsset& asset) {
        assert(!live);
        live = asset.codec;
        assert((live == VaeCodec::Ear) == !asset.audio_stats.empty());
        log += live == VaeCodec::Wan22 ? 'W' : live == VaeCodec::Ear ? 'A' : 'T';
        if (fail == 'l') throw std::runtime_error("load");
    }
    void encode() {
        assert(live == VaeCodec::Wan22);
        log += 'e';
        if (fail == 'e') throw std::runtime_error("encode");
    }
    void decode() {
        assert(live && live != VaeCodec::Wan22);
        log += 'd';
        if (fail == 'd') throw std::runtime_error("decode");
    }
    void release(VaeCodec codec) noexcept {
        assert(live == codec);
        live.reset();
        log += '-';
    }
};

static void rejects(auto action) {
    try { action(); }
    catch (const std::runtime_error&) { return; }
    assert(false);
}

using namespace magi2_fixtures;

int main() {
    using enum GenerationMode;
    const auto root = fs::temp_directory_path() /
        ("magi2-vae-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    assert(fs::create_directory(root));
    ModelPaths p;
    p.magi2_dir = p.turbo_vaed = root;
    p.text_encoder = "unused";
    p.config_json = root / "config.json";
    std::ofstream(p.config_json) << R"({"wan22_vae":null,"ear_vae":null})";
    assert(resolve_model_paths(T2I, p).wan22_vae.empty());
    assert(resolve_model_paths(T2V, p, false).ear_vae.empty());
    rejects([&] { resolve_model_paths(I2I, p); });

    Recorder r;
    auto run = [&](GenerationMode mode, bool audio = false) {
        r.log.clear();
        run_vae_stages(mode, p, audio, r, [&] { assert(!r.live); r.log += 'D'; });
        return r.log;
    };
    const auto model = root / "model.safetensors";
    turbo(model);
    assert(run(T2I, true) == "DTd-");
    assert(run(T2V) == "DTd-");
    rejects([&] { run(I2I); });
    assert(r.log.empty());
    p.wan22_vae = root / "Wan2.2_VAE.pth";
    archive(p.wan22_vae, "wrong/data.pkl", 2818839170ULL);
    rejects([&] { run(I2V); });
    archive(p.wan22_vae, "Wan2.2_VAE/data.pkl", 2818839170ULL);
    for (auto mode : {I2I, I2V, R2V}) assert(run(mode) == "We-DTd-");
    for (char failure : {'l', 'e', 'd'}) {
        r.fail = failure;
        rejects([&] { run(I2I); });
        assert(!r.live && r.log.back() == '-');
    }
    r.fail = 0;
    rejects([&] { run(T2V, true); });
    p.ear_vae = root / "ear_vae_44k.pyt";
    archive(p.ear_vae, "ear_vae_44k/data.pkl", 591453838);
    rejects([&] { run(T2V, true); });
    const auto stats = root / "audio_latent_stats.safetensors";
    std::string json = R"({"mean":{"dtype":"F32","shape":[64],"data_offsets":[0,256]},"std":{"dtype":"F32","shape":[64],"data_offsets":[256,512]}})";
    tensors(stats, json, 512);
    assert(run(R2V, true) == "We-DTd-Ad-");
    json.replace(json.find("std"), 3, "bad");
    tensors(stats, json, 512);
    rejects([&] { run(T2V, true); });
    assert(r.log.empty());
    assert(run(T2V) == "DTd-");
    // Keep payload, dtype, count and input shape intact but corrupt a role.
    {
        std::fstream f(model, std::ios::binary | std::ios::in | std::ios::out);
        std::string header(20000, ' ');
        f.read(header.data(), 20000);
        const auto pos = header.find("decoder.conv_out.conv.bias");
        assert(pos != std::string::npos);
        f.seekp(static_cast<std::streamoff>(pos + 15));
        f.put('x');
    }
    rejects([&] { run(T2V); });
    fs::resize_file(model, 12);
    rejects([&] { run(T2I); });
    tensors(model, "{}", 0);
    rejects([&] { run(T2I); });
    fs::remove_all(root);
}
