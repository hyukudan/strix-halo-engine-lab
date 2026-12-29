#include "strix/models/magi2/magi2_pipeline.hpp"
#include "magi2_vae_fixtures.hpp"
#include "wfmt/gguf_test_builder.hpp"

#include <cassert>
#include <chrono>

namespace {
using namespace strix::magi2;
using namespace magi2_fixtures;
using enum GenerationMode;
using enum VaeCodec;

struct Fixture {
    fs::path root = fs::temp_directory_path() /
        ("magi2-pipeline-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ModelPaths paths{root, root / "text.gguf", root, root / "ear", root / "wan", {}};

    Fixture() {
        if (!fs::create_directory(root)) throw std::runtime_error("fixture directory");
    }
    ~Fixture() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    void prepare() const {
        Builder builder;
        builder.str("general.architecture", "qwen35");
        builder.u32("qwen35.block_count", 64);
        builder.u32("qwen35.embedding_length", 5120);
        builder.tensor("test.weight", {1}, 0, 4);
        const auto data = builder.build();
        check(parse(data).metadata_count == 3, "text metadata");
        std::ofstream(paths.text_encoder, std::ios::binary) << data;
        turbo(root / "model.safetensors");
        std::ofstream(root / "model.safetensors.index.json") << R"({"metadata":{"total_size":41},"weight_map":{
            "p.weight":"d.safetensors","p.comfy_quant":"d.safetensors",
            "p.weight_scale":"d.safetensors","p.weight_scale_2":"d.safetensors"}})";
        std::string json = R"({
            "p.weight_scale_2":{"dtype":"F32","shape":[],"data_offsets":[0,4]},
            "p.weight_scale":{"dtype":"F8_E4M3","shape":[2,1],"data_offsets":[4,6]},
            "p.comfy_quant":{"dtype":"U8","shape":[19],"data_offsets":[6,25]},
            "p.weight":{"dtype":"U8","shape":[2,8],"data_offsets":[25,41]}})";
        while (json.size() % 8) json += ' ';
        tensors(root / "d.safetensors", json, 41);
    }
};

struct Failure {};
// T/W/D/V/A load text, Wan, DiT, Turbo and EAR. Lowercase releases them.
// E/I encode text/image, B starts the stack, N updates the latent, P/S decode pixels/sound.
struct Binding {
    std::string log;
    char fail{};
    VaeCodec codec{};
    std::vector<float> image, latent;
    float pixels{}, audio{};
    dit::Mode seen{};
    void event(char c) {
        log += c;
        if (fail == c) throw Failure{};
    }
    std::pair<Bytes, Bytes> stage_bytes(Stage) const { return {1, 2}; }
    struct Encoder {
        Binding& b;
        ~Encoder() { b.log += 't'; }
        float encode(const TextRequest&) { b.event('E'); return 3; }
    };
    Encoder load_text(const fs::path&, const gguf::FileInfo&) {
        event('T');
        return {*this};
    }
    void load(const VaeAsset& asset) {
        codec = asset.codec;
        event(codec == Wan22 ? 'W' : codec == Ear ? 'A' : 'V');
    }
    void encode() { event('I'); image = {6}; }
    std::span<const float> image_latents() const { return image; }
    void set_latents(std::vector<float> x) { latent = std::move(x); }
    void decode() {
        event(codec == Ear ? 'S' : 'P');
        if (codec == Ear) audio = latent.at(0) * 2;
        else pixels = latent.at(0);
    }
    void release(VaeCodec c) noexcept {
        assert(c == codec);
        log += c == Wan22 ? 'w' : c == Ear ? 'a' : 'v';
    }
    struct Adapter {
        Binding& b;
        float context;
        alignas(16) std::array<std::uint8_t, 8192> codes{};
        alignas(16) std::array<std::uint8_t, 1024> scales{};
        std::array<float, 1> secondary{1};
        Bytes blocks{};
        ~Adapter() { b.log += 'd'; }
        dit::Weights bind(Bytes, dit::Op, Bytes) const {
            dit::View view{1, 128, 128, codes, scales, secondary};
            return {view, view};
        }
        uma::Counts assignments(Bytes) const { return {1}; }
        void residency(Bytes, Bytes, const uma::Counts&) {}
        std::vector<float> embed(dit::Input in, std::span<const float> x) {
            b.seen = in.mode;
            return {x.front() + context};
        }
        void execute(Bytes block, dit::Op op, std::span<float> x, const dit::Weights&, Bytes) {
            if (op == dit::Op::mhc_attn_pre) {
                assert(block == blocks);
                ++blocks;
                if (!block) b.event('B');
                x.front() += 1;
            }
        }
        void denoise(dit::Input, std::span<const float> hidden, std::span<float> x) {
            assert(blocks == 40);
            b.event('N');
            x.front() = hidden.front();
        }
    };
    Adapter load_dit(const safetensors::Checkpoint& cp, float context) {
        assert(cp.projections.contains("p.weight"));
        event('D');
        return {*this, context};
    }
};
} // namespace

int main() {
    Fixture f;
    f.prepare();
    auto run = [&](GenerationMode mode, Binding& b) {
        TextRequest req{mode, {}, {}, {}, {}};
        if (needs_reference(mode)) {
            req.edit_instruction = "edit";
            req.conditioning_tags = {"image"};
        } else req.prompt = "draw";
        const std::array noise{2.0f};
        const auto life = run_pipeline(f.paths, req, noise, needs_reference(mode) ? 0.5f : 1,
                                       10, {1, 7, 2}, b);
        assert(life.stage() == Stage::Complete && life.peak_committed_bytes() == 10);
    };
    auto verify = [&](GenerationMode mode, dit::Mode expected, const char* log, float pixels) {
        for (int repeat = 0; repeat < 2; ++repeat) {
            Binding b;
            run(mode, b);
            assert(b.log == log && b.seen == expected && b.pixels == pixels);
            assert(b.audio == (video_output(mode) ? pixels * 2 : 0));
        }
    };
    verify(T2I, dit::Mode::t2i, "TEtDBNdVPv", 45);
    archive(f.paths.wan22_vae, "Wan2.2_VAE/data.pkl", 2818839170ULL);
    verify(I2I, dit::Mode::i2i, "TEtWIwDBNdVPv", 47);
    Binding missing;
    try { run(I2V, missing); assert(false); }
    catch (const std::runtime_error&) { assert(missing.log.empty()); }
    archive(f.paths.ear_vae, "ear_vae_44k/data.pkl", 591453838);
    tensors(f.root / "audio_latent_stats.safetensors",
            R"({"mean":{"dtype":"F32","shape":[64],"data_offsets":[0,256]},"std":{"dtype":"F32","shape":[64],"data_offsets":[256,512]}})", 512);
    verify(T2V, dit::Mode::t2v, "TEtDBNdVPvASa", 45);
    verify(I2V, dit::Mode::i2v, "TEtWIwDBNdVPvASa", 47);
    verify(R2V, dit::Mode::r2v, "TEtWIwDBNdVPvASa", 47);
    for (std::string expected : {"TEt", "TEtWw", "TEtWIw", "TEtWIwDBd", "TEtWIwDBNd",
                                 "TEtWIwDBNdVv", "TEtWIwDBNdVPv", "TEtWIwDBNdVPvAa", "TEtWIwDBNdVPvASa"}) {
        Binding b;
        b.fail = expected[expected.size() - 2];
        try { run(R2V, b); assert(false); }
        catch (const Failure&) { assert(b.log == expected); }
    }
    return failures;
}
