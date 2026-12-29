#include "magi2_pipeline_fixture.hpp"

#include <cassert>

namespace {
using namespace strix::magi2;
using namespace magi2_fixtures;
using enum GenerationMode;
using enum VaeCodec;

struct Failure {};
// T/W/D/V/A load text, Wan, DiT, Turbo and EAR. Lowercase releases them.
// E/I encode text/image, B starts the stack, N updates the latent, P/S decode pixels/sound.
struct Binding {
    std::string log;
    char fail{};
    VaeCodec codec{};
    std::vector<float> image;
    dit::Latents latent;
    int evaluations{};
    ModelConfig expected{};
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
    void encode() { event('I'); image.assign(48, 6); }
    std::span<const float> image_latents() const { return image; }
    std::size_t text_rows(float) const { return 1; }
    void encode_references(dit::References& refs) {
        event('I');
        refs.images.push_back({std::vector<float>(48, 6)});
    }
    void set_latents(dit::Latents x) { latent = std::move(x); }
    void decode() {
        event(codec == Ear ? 'S' : 'P');
        if (codec == Ear) audio = latent.audio.at(0);
        else pixels = latent.video.at(0);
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
        std::vector<float> embed(const dit::Evaluation& in) {
            const auto x = in.video;
            const auto& cfg = b.expected;
            const float t = float(cfg.steps - b.evaluations) / float(cfg.steps);
            const float vt = cfg.shift * t / (1 + (cfg.shift - 1) * t);
            const float at = cfg.audio_shift * t / (1 + (cfg.audio_shift - 1) * t);
            assert(in.video_t.back() == vt && in.audio_t == at);
            if (!in.audio.empty()) assert(std::abs(in.audio.front() - (10 - 2 * (1 - at))) < 1e-5f);
            if (in.mode == dit::Mode::i2v) {
                assert(in.video_t.front() == 0);
                for (std::size_t c = 0; c < 48; ++c) {
                    assert(x[2 * c] == 6);
                    assert(std::abs(x[2 * c + 1] - (1 + vt)) < 1e-5f);
                }
            }
            if (in.mode == dit::Mode::r2v) {
                assert(in.references.size() == 1 && in.references[0].values[0] == 6);
                assert(std::abs(x.front() - (1 + vt)) < 1e-5f);
            }
            b.seen = in.mode;
            return {x.front() + context};
        }
        void execute(Bytes block, dit::Op op, std::span<float> x, const dit::Weights&, Bytes) {
            if (op == dit::Op::mhc_attn_pre) {
                assert(block == blocks);
                ++blocks;
                if (!block && !b.evaluations) b.event('B');
                x.front() += 1;
            }
        }
        dit::Latents velocity(const dit::Evaluation& in, std::span<const float> hidden) {
            assert(blocks == 40);
            assert(std::abs(hidden.front() - in.video.front() - context - 40) < 1e-4f);
            blocks = 0;
            if (!b.evaluations++) b.event('N');
            return {std::vector<float>(in.video.size(), 1), std::vector<float>(in.audio.size(), 2)};
        }
    };
    Adapter load_dit(const safetensors::Checkpoint& cp, float context, const ModelConfig& cfg) {
        assert(cfg.steps == expected.steps && cfg.route_scale == expected.route_scale);
        assert(cp.projections.contains("p.weight"));
        event('D');
        return {*this, context};
    }
};
} // namespace

int main() {
    Fixture f;
    f.prepare();
    auto run = [&](GenerationMode mode, Binding& b, SamplingOptions options = {}) {
        TextRequest req{mode, {}, {}, {}, {}};
        if (mode == I2I) {
            req.edit_instruction = "edit";
            req.conditioning_tags = {"image"};
        } else req.prompt = "draw";
        const bool video = video_output(mode);
        std::vector<float> frames(video ? 96 : 48, 2), sound(video ? 64 : 0, 10);
        const dit::Noise noise{frames, video ? 2u : 1u, sound};
        const auto life = run_pipeline(f.paths, req, noise, mode == I2I ? 0.5f : 1,
                                       10, {1, 7, 2}, b, options);
        assert(life.stage() == Stage::Complete && life.peak_committed_bytes() == 10);
    };
    auto verify = [&](GenerationMode mode, dit::Mode expected, const char* log, float pixels) {
        for (int repeat = 0; repeat < 2; ++repeat) {
            Binding b;
            run(mode, b);
            assert(b.log == log && b.seen == expected && b.evaluations == 16 && std::abs(b.pixels - pixels) < 1e-5f);
            assert(std::abs(b.audio - (video_output(mode) ? 8 : 0)) < 1e-5f);
        }
    };
    verify(T2I, dit::Mode::t2i, "TEtDBNdVPv", 1);
    archive(f.paths.wan22_vae, "Wan2.2_VAE/data.pkl", 2818839170ULL);
    verify(I2I, dit::Mode::i2i, "TEtWIwDBNdVPv", 3);
    Binding missing;
    try { run(I2V, missing); assert(false); }
    catch (const std::runtime_error&) { assert(missing.log.empty()); }
    archive(f.paths.ear_vae, "ear_vae_44k/data.pkl", 591453838);
    tensors(f.root / "audio_latent_stats.safetensors",
            R"({"mean":{"dtype":"F32","shape":[64],"data_offsets":[0,256]},"std":{"dtype":"F32","shape":[64],"data_offsets":[256,512]}})", 512);
    verify(T2V, dit::Mode::t2v, "TEtDBNdVPvASa", 1);
    verify(I2V, dit::Mode::i2v, "TEtWIwDBNdVPvASa", 6);
    verify(R2V, dit::Mode::r2v, "TEtWIwDBNdVPvASa", 1);
    for (std::string expected : {"TEt", "TEtWw", "TEtWIw", "TEtWIwDBd", "TEtWIwDBNd",
                                 "TEtWIwDBNdVv", "TEtWIwDBNdVPv", "TEtWIwDBNdVPvAa", "TEtWIwDBNdVPvASa"}) {
        Binding b;
        b.fail = expected[expected.size() - 2];
        try { run(R2V, b); assert(false); }
        catch (const Failure&) { assert(b.log == expected); }
    }
    const auto path = f.root / "magi2.json";
    const std::string config = R"({
        "arch_config":{"num_layers":40,"video_in_channels":48,"audio_in_channels":64,
            "mhc_config":{"num_stream":4},"use_multimodal_rope":true,
            "moe_config":{"num_heads":16,"num_experts":256,"top_k":8,"route_scale":4.5}},
        "evaluation_config":{"num_inference_steps":12,"shift":6,"audio_shift":2,
            "data_proxy_config":{"audio_latent_fps":43.066,"time_pos_fps":5}}})";
    std::ofstream(path) << config;
    const auto cfg = model_config(f.root);
    assert(cfg.steps == 12 && cfg.shift == 6 && cfg.audio_shift == 2 && cfg.route_scale == 4.5f);
    assert(cfg.multimodal_rope && cfg.audio_latent_fps == 43.066f && cfg.time_pos_fps == 5);
    Binding configured;
    configured.expected = cfg;
    run(T2V, configured);
    assert(configured.evaluations == 12);
    Binding overridden;
    overridden.expected = cfg;
    overridden.expected.steps = 3;
    run(I2V, overridden, {.steps = 3});
    assert(overridden.evaluations == 3 && overridden.pixels == 6);
    for (const auto& key : {"num_heads", "shift", "top_k", "num_inference_steps"}) {
        auto invalid = config;
        const auto start = invalid.find(':', invalid.find(key)) + 1;
        invalid.replace(start, invalid.find(',', start) - start, "0");
        std::ofstream(path) << invalid;
        try { model_config(f.root); assert(false); }
        catch (const std::exception&) {}
    }
    return failures;
}
