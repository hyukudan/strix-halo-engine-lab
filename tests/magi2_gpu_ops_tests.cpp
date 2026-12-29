#include "strix/models/magi2/magi2_gpu_ops.hpp"
#include "magi2_pipeline_fixture.hpp"

#include <cassert>
#include <optional>

namespace {
using namespace strix::magi2;
using namespace magi2_fixtures;
using enum GenerationMode;
using enum dit::Op;

// CPU trace only. No kernels, device memory or peer transport.
struct Trace final : gpu::Backend {
    GenerationMode mode{};
    std::string events;
    Bytes heads{}, experts{}, reductions{}, blocks{};
    bool fail_reduce{}, missing_text{}, invalid_weights{};

    std::pair<Bytes, Bytes> stage_bytes(Stage, gpu::Partition) override { return {2, 1}; }

    struct Text final : gpu::TextEncoder {
        Trace& t;
        explicit Text(Trace& trace) : t(trace) {}
        ~Text() override { t.events += 't'; }
        std::unique_ptr<gpu::Conditioning> encode(const TextRequest& req) override {
            t.mode = req.mode;
            if (t.missing_text) return {};
            return std::make_unique<gpu::Conditioning>();
        }
    };
    std::unique_ptr<gpu::TextEncoder> load_qwen35(const fs::path&, const gguf::FileInfo& h) override {
        assert(h.metadata_count == 3);
        events += 'T';
        return std::make_unique<Text>(*this);
    }
    void load_vae(const VaeAsset& asset) override {
        events += asset.codec == VaeCodec::Wan22 ? 'W' : asset.codec == VaeCodec::Ear ? 'A' : 'V';
    }
    std::vector<float> encode_wan22() override { events += 'I'; return std::vector<float>(48, 6); }
    void encode_references(VaeCodec codec, dit::References& refs) override {
        events += 'I';
        if (codec == VaeCodec::Ear) refs.audio.push_back({std::vector<float>(64, 8)});
        else refs.images.push_back({std::vector<float>(48, 6)});
    }
    void decode_turbo(std::span<const float> x) override {
        assert(x.front() == (mode == I2V ? 6 : mode == I2I ? 4 : 2));
        events += 'P';
    }
    void decode_ear(std::span<const float> x) override {
        assert(x.size() == 64 && std::abs(x.front() - 9) < 1e-5f);
        events += 'S';
    }
    void release_vae(VaeCodec) noexcept override { events += '-'; }

    struct Session final : gpu::DitSession {
        Trace& t;
        gpu::Partition p;
        std::array<bool, moe_layers> loaded{};
        std::optional<strix::exec::LayerSweep> stream;
        strix::exec::LayerSweep* sweep() override { return &stream.value(); }
        Bytes prepared = uma::heads;
        sharding::Phase pending{};
        alignas(16) std::array<std::uint8_t, 8192> codes{};
        alignas(16) std::array<std::uint8_t, 1024> scales{};
        std::array<float, 1> secondary{1};

        Session(Trace& trace, gpu::Partition part) : t(trace), p(part) {}
        ~Session() override { t.events += 'd'; }
        std::vector<float> embed(const dit::Evaluation& in) override {
            stream.emplace(moe_layers, [this](Bytes l, Bytes bank, std::stop_token) {
                assert(bank == l % 2);
                loaded[l] = true;
            });
            loaded.fill(false);
            assert(in.mode == dit_mode(t.mode));
            assert(in.video.front() == (t.mode == I2V ? 6 : t.mode == I2I ? 4 : 2));
            if (t.mode == R2V) {
                assert(in.references.size() == 2 && in.references[0].audio && !in.references[1].audio);
                assert(in.references[0].values[0] == 8 && in.references[1].values[0] == 6);
                assert(in.references[0].coords[0] != in.references[1].coords[0]);
            }
            return {1};
        }
        uma::Counts assignments(Bytes head) override {
            assert(head == p.rank * 8 + t.heads % (16 / p.ranks));
            uma::Counts rows{};
            rows.back() = 3;
            return rows;
        }
        void residency(Bytes layer, Bytes head, const uma::Counts& rows) override {
            assert(loaded.at(layer));
            assert(layer + dit::first_moe == t.blocks && rows.back() == 3);
            prepared = head;
            ++t.heads;
        }
        dit::Weights bind(Bytes, dit::Op op, Bytes expert) override {
            if (op == routed) {
                assert(expert == prepared * uma::width + uma::width - 1);
                prepared = uma::heads;
            }
            if (t.invalid_weights) return {};
            dit::View view{1, 128, 128, codes, scales, secondary};
            return {view, view};
        }
        void reduce(Bytes block, sharding::Phase phase) override {
            if (t.fail_reduce) throw std::runtime_error("peer failure");
            assert(block == t.blocks && pending == sharding::Phase{});
            assert(phase == (t.reductions % 2 ? sharding::Phase::ffn : sharding::Phase::attention));
            pending = phase;
            ++t.reductions;
        }
        void execute(Bytes block, dit::Op op, std::span<float>, const dit::Weights& w, Bytes) override {
            assert(t.blocks == block);
            if (op == routed) {
                assert(w.second.valid_layout());
                ++t.experts;
            }
            if (op == mhc_mlp_post || op == mhc_attn_post) {
                if (p.ranks == 2)
                    assert(pending == (op == mhc_mlp_post ? sharding::Phase::ffn : sharding::Phase::attention));
                pending = {};
            } else assert(pending == sharding::Phase{});
            if (op == mhc_mlp_post) ++t.blocks;
        }
        dit::Latents velocity(const dit::Evaluation& in, std::span<const float>) override {
            assert(t.blocks == 40);
            t.blocks = 0;
            t.events += 'N';
            return {std::vector<float>(in.video.size()), std::vector<float>(in.audio.size(), 1)};
        }
    };
    std::unique_ptr<gpu::DitSession> load_nvfp4(const safetensors::Checkpoint& cp,
                                                const gpu::Conditioning&, gpu::Partition p, const ModelConfig& cfg) override {
        assert(cfg.steps == 16 && cfg.route_scale == 5.16f);
        assert(cp.projections.contains("p.weight"));
        events += 'D';
        return std::make_unique<Session>(*this, p);
    }
};
} // namespace

int main() {
    Fixture f;
    f.prepare();
    archive(f.paths.wan22_vae, "Wan2.2_VAE/data.pkl", 2818839170ULL);
    archive(f.paths.ear_vae, "ear_vae_44k/data.pkl", 591453838);
    tensors(f.root / "audio_latent_stats.safetensors",
            R"({"mean":{"dtype":"F32","shape":[64],"data_offsets":[0,256]},"std":{"dtype":"F32","shape":[64],"data_offsets":[256,512]}})", 512);
    auto run = [&](Trace& t, GenerationMode mode, gpu::Partition p) {
        gpu::GpuOps ops(t, p);
        TextRequest req{mode, {}, {}, {}, {}};
        if (mode == I2I) {
            req.edit_instruction = "edit";
            req.conditioning_tags = {"image"};
        } else req.prompt = "draw";
        const bool video = video_output(mode);
        std::vector<float> frames(video ? 96 : 48, 2), sound(video ? 64 : 0, 10);
        const dit::Noise noise{frames, video ? 2u : 1u, sound};
        const auto life = run_pipeline(f.paths, req, noise, mode == I2I ? 0.5f : 1,
                                       10, {1, 7, 2}, ops, {.audio_reference = mode == R2V});
        assert(life.stage() == Stage::Complete);
    };
    for (auto mode : {T2I, I2I, T2V, I2V, R2V}) {
        for (gpu::Partition p : {gpu::Partition{}, {2, 0}, {2, 1}}) {
            Trace t;
            run(t, mode, p);
            std::string expected = "Tt";
            if (mode == R2V) expected += "AI-";
            if (needs_reference(mode)) expected += "WI-";
            expected += "D" + std::string(16, 'N') + "dVP-";
            if (video_output(mode)) expected += "AS-";
            assert(t.mode == mode && t.events == expected);
            assert(t.heads == 16 * moe_layers * uma::heads / p.ranks && t.experts == t.heads);
            assert(t.reductions == (p.ranks == 2 ? 1280 : 0));
        }
    }
    Trace bad;
    try { run(bad, T2I, {2, 2}); assert(false); }
    catch (const std::invalid_argument&) { assert(bad.events.empty()); }
    Trace missing;
    missing.missing_text = true;
    try { run(missing, T2I, {}); assert(false); }
    catch (const std::runtime_error&) { assert(missing.events == "Tt"); }
    Trace invalid;
    invalid.invalid_weights = true;
    try { run(invalid, T2I, {}); assert(false); }
    catch (const std::invalid_argument&) { assert(invalid.events == "TtDd"); }
    Trace peer;
    peer.fail_reduce = true;
    try { run(peer, R2V, {2, 1}); assert(false); }
    catch (const std::runtime_error&) { assert(peer.events == "TtAI-WI-Dd"); }
    return failures;
}
