// Host unit tests for NemoChonk-Flash-422B native Pixtral-style vision adapter on the shared vision core.
// No checkpoint files or GPU required: uses a small synthetic tower with the real safetensors tensor names.
#include "nemochonk/vision_adapter.hpp"
#include "strix/vision/compare.hpp"
#include "strix/vision/encoder.hpp"
#include "strix/vision/host_math.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nc = strix::nemochonk;
namespace vis = strix::vision;

namespace {

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "FAIL line " << __LINE__ << ": " << #cond << "\n";                        \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

#define CHECK_THROWS(expr)                                                                         \
    do {                                                                                           \
        bool threw = false;                                                                        \
        try {                                                                                      \
            (void)(expr);                                                                          \
        } catch (const std::invalid_argument&) {                                                   \
            threw = true;                                                                          \
        }                                                                                          \
        if (!threw) {                                                                              \
            std::cerr << "FAIL line " << __LINE__ << ": expected throw for " << #expr << "\n";     \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

class MemWeights final : public vis::WeightSource {
public:
    void add(const std::string& name, std::size_t rows, std::size_t cols, float seed) {
        std::vector<float> v(rows * cols);
        for (std::size_t i = 0; i < v.size(); ++i)
            v[i] = 0.05F * std::sin(seed + static_cast<float>(i) * 0.37F);
        data_[name] = {std::move(v), rows, cols};
    }
    bool has(std::string_view name) const override { return data_.find(std::string(name)) != data_.end(); }
    vis::Tensor tensor(std::string_view name) override {
        auto it = data_.find(std::string(name));
        if (it == data_.end()) throw std::out_of_range("missing " + std::string(name));
        auto& e = it->second;
        return vis::Tensor{e.vals.data(), vis::Tensor::Type::f32, e.rows, e.cols};
    }
    const std::vector<float>& raw(const std::string& name) const { return data_.at(name).vals; }

private:
    struct Entry {
        std::vector<float> vals;
        std::size_t rows = 0, cols = 0;
    };
    std::map<std::string, Entry> data_;
};

nc::VisionConfig tiny_config() {
    nc::VisionConfig c;
    c.image_token_id = 10;
    c.image_break_token_id = 12;
    c.image_end_token_id = 13;
    c.num_hidden_layers = 2;
    c.hidden_size = 8;
    c.intermediate_size = 16;
    c.num_attention_heads = 2;  // head_dim = 4 (divisible by 4 for 2D RoPE)
    c.patch_size = 2;
    c.num_channels = 3;
    c.image_size = 16;
    c.max_image_size = 16;
    c.rope_theta = 10000.0F;
    c.spatial_merge_size = 2;
    c.add_pre_mm_projector_layer_norm = true;
    c.adapter_bias = false;
    c.projector_gelu_tanh_approximate = true;
    c.text_hidden_size = 6;
    c.rms_norm_eps = 1e-5F;
    return c;
}

MemWeights make_weights(const nc::VisionConfig& c) {
    MemWeights w;
    const std::size_t H = c.hidden_size, M = c.intermediate_size, D = c.text_hidden_size;
    const std::size_t P = std::size_t{c.num_channels} * c.patch_size * c.patch_size;
    w.add("vision_encoder.patch_conv.weight", H, P, 1.0F);
    w.add("vision_encoder.ln_pre.weight", H, 1, 2.0F);
    for (unsigned l = 0; l < c.num_hidden_layers; ++l) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        const float s = 3.0F + static_cast<float>(l) * 10.0F;
        w.add(p + "attention_norm.weight", H, 1, s + 0.1F);
        w.add(p + "attention.wq.weight", H, H, s + 0.2F);
        w.add(p + "attention.wk.weight", H, H, s + 0.3F);
        w.add(p + "attention.wv.weight", H, H, s + 0.4F);
        w.add(p + "attention.wo.weight", H, H, s + 0.5F);
        w.add(p + "ffn_norm.weight", H, 1, s + 0.6F);
        w.add(p + "feed_forward.w1.weight", M, H, s + 0.7F);
        w.add(p + "feed_forward.w2.weight", H, M, s + 0.8F);
        w.add(p + "feed_forward.w3.weight", M, H, s + 0.9F);
    }
    w.add("pre_mm_projector_norm.weight", H, 1, 41.0F);
    w.add("patch_merger.merging_layer.weight", H, c.merge_input_size(), 42.0F);
    w.add("vision_language_adapter.w_in.weight", D, H, 43.0F);
    w.add("vision_language_adapter.w_out.weight", D, D, 44.0F);
    return w;
}

std::string sha_a() { return std::string(64, 'a'); }
std::string sha_b() { return std::string(64, 'b'); }

bool test_parse_and_validate() {
    constexpr std::string_view kRealParams = R"({
        "dim": 5632,
        "norm_eps": 1e-5,
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": 6144,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2,
            "hidden_size": 2048,
            "num_channels": 3,
            "image_size": 1540,
            "max_image_size": 1540,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": true,
            "adapter_bias": false,
            "projector_gelu_tanh_approximate": true
        }
    })";
    const nc::VisionConfig c = nc::parse_vision_config(kRealParams);
    CHECK(c.num_hidden_layers == 30);
    CHECK(c.hidden_size == 2048);
    CHECK(c.head_dim() == 128);
    CHECK(c.intermediate_size == 6144);
    CHECK(c.text_hidden_size == 5632);
    CHECK(c.merge_input_size() == 8192);
    CHECK(c.image_token_id == 10);
    CHECK(c.image_break_token_id == 12);
    CHECK(c.image_end_token_id == 13);
    CHECK(c.max_grid_tokens() == 55U * 55U);

    // Exact inventory count: patch_conv + ln_pre + 30*9 + pre_mm_projector_norm + merging_layer + w_in + w_out = 276
    const auto specs = nc::vision_tensor_specs(c);
    CHECK(specs.size() == 276U);

    // Real Flash-422B vision tower (hidden=2048, heads=16, head_dim=128, intermediate=6144, layers=30) must run on HIP.
    nc::VisionAdapter real_adapter(c, sha_a());
    std::string why;
    CHECK(vis::hip_supported(real_adapter.config(), &why));

    // Reject bad mm_projector_id
    CHECK_THROWS(nc::parse_vision_config(R"({"vision_encoder":{"mm_projector_id":"linear"}})"));
    // Reject bad head_dim / rope_theta
    nc::VisionConfig bad = c;
    bad.num_attention_heads = 3;
    CHECK_THROWS(nc::validate_vision_config(bad));
    bad = c;
    bad.rope_theta = 0.5F;
    CHECK_THROWS(nc::validate_vision_config(bad));
    return true;
}

bool test_patches_and_framing() {
    const nc::VisionConfig c = tiny_config();
    nc::VisionAdapter adapter(c, sha_a());

    // 7x5 image -> cell=4 -> rounded up to 8x8 -> patch grid 4x4 -> merged 2x2 (4 tokens)
    vis::Image img{7, 5, std::vector<std::uint8_t>(7U * 5U * 3U, 128)};
    const vis::PatchGrid g = adapter.patches(img);
    CHECK(g.grid_h == 4 && g.grid_w == 4 && g.rows == 16);
    CHECK(g.patch_dim == 12);
    CHECK(adapter.rows_for_size(7, 5) == 4);
    CHECK(g.y[0] == 0 && g.x[0] == 0);
    CHECK(g.y[15] == 3 && g.x[15] == 3);

    // Framing tokens for 2x2 merged grid: [10, 10, 12, 10, 10, 13]
    const auto framed = nc::build_image_prompt_tokens(2, 2, c);
    CHECK((framed == std::vector<std::uint32_t>{10, 10, 12, 10, 10, 13}));

    // Empty image rejected
    CHECK_THROWS(adapter.patches(vis::Image{}));
    // Malformed grids rejected by layout()
    vis::PatchGrid odd = g;
    odd.grid_h = 3;
    odd.grid_w = 4;
    odd.rows = 12;
    odd.y.resize(12);
    odd.x.resize(12);
    CHECK_THROWS(adapter.layout(odd));

    vis::PatchGrid mismatch = g;
    mismatch.rows = 15;
    CHECK_THROWS(adapter.layout(mismatch));
    return true;
}

bool test_projector_and_end_to_end() {
    const nc::VisionConfig c = tiny_config();
    MemWeights src = make_weights(c);
    nc::VisionAdapter adapter(c, sha_a());
    vis::EncoderWeights ew;
    adapter.bind(src, ew);

    const vis::EncoderConfig ecfg = adapter.config();
    CHECK(ecfg.embed_norm);
    CHECK(!ecfg.final_norm);
    CHECK(ecfg.norm == vis::EncoderConfig::Norm::rmsnorm);
    CHECK(ecfg.mlp == vis::EncoderConfig::Mlp::swiglu);
    vis::validate(ecfg, ew);

    vis::Image img{8, 8, std::vector<std::uint8_t>(8U * 8U * 3U, 96)};
    const vis::PatchGrid g = adapter.patches(img);
    const vis::PositionInputs pos = adapter.positions(ecfg, ew, g);
    vis::ReferenceEncoder enc(ecfg, ew);
    vis::EncoderOutput hidden = enc.encode(g, pos);

    vis::ProjectedRows proj;
    adapter.project(hidden, g, enc, proj);
    const vis::SpanLayout lay = adapter.layout(g);
    CHECK(proj.rows == lay.rows());
    CHECK(proj.rows == 4U);
    CHECK(proj.width == c.text_hidden_size);
    CHECK(lay.real_token_id == c.image_token_id);

    // Direct independent FP64 formula for project()
    const std::size_t H = c.hidden_size, D = c.text_hidden_size, R = c.spatial_merge_size;
    const auto& pn = src.raw("pre_mm_projector_norm.weight");
    const auto& mw = src.raw("patch_merger.merging_layer.weight");
    const auto& wi = src.raw("vision_language_adapter.w_in.weight");
    const auto& wo = src.raw("vision_language_adapter.w_out.weight");
    std::vector<double> normed(hidden.hidden.size());
    for (std::size_t r = 0; r < hidden.rows; ++r) {
        double ss = 0.0;
        for (std::size_t k = 0; k < H; ++k) {
            const double v = hidden.hidden[r * H + k];
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(H) + c.rms_norm_eps);
        for (std::size_t k = 0; k < H; ++k) normed[r * H + k] = hidden.hidden[r * H + k] * inv * pn[k];
    }
    const std::size_t tokens = 4U, min = R * R * H;
    double max_diff = 0.0;
    for (unsigned my = 0; my < 2; ++my) {
        for (unsigned mx = 0; mx < 2; ++mx) {
            const std::size_t t = my * 2U + mx;
            std::vector<double> merged(min);
            for (unsigned dy = 0; dy < R; ++dy)
                for (unsigned dx = 0; dx < R; ++dx)
                    for (std::size_t k = 0; k < H; ++k)
                        merged[k * R * R + dy * R + dx] = normed[((my * R + dy) * g.grid_w + (mx * R + dx)) * H + k];
            std::vector<double> mp(H, 0.0);
            for (std::size_t o = 0; o < H; ++o)
                for (std::size_t k = 0; k < min; ++k) mp[o] += merged[k] * mw[o * min + k];
            std::vector<double> mid(D, 0.0);
            for (std::size_t o = 0; o < D; ++o) {
                double acc = 0.0;
                for (std::size_t k = 0; k < H; ++k) acc += mp[k] * wi[o * H + k];
                mid[o] = 0.5 * acc * (1.0 + std::tanh(0.79788456080286535588 * (acc + 0.044715 * acc * acc * acc)));
            }
            for (std::size_t o = 0; o < D; ++o) {
                double acc = 0.0;
                for (std::size_t k = 0; k < D; ++k) acc += mid[k] * wo[o * D + k];
                const double ref_bf16 = static_cast<double>(vis::from_bf16(vis::to_bf16(static_cast<float>(acc))));
                const double got_bf16 = static_cast<double>(vis::from_bf16(proj.bf16[t * D + o]));
                max_diff = std::max(max_diff, std::abs(ref_bf16 - got_bf16));
            }
        }
    }
    CHECK(tokens == proj.rows);
    CHECK(max_diff <= 1e-4);
    return true;
}

bool test_identity() {
    const nc::VisionConfig c = tiny_config();
    nc::VisionAdapter a1(c, sha_a());
    nc::VisionAdapter a2(c, sha_a());
    nc::VisionAdapter b1(c, sha_b());
    nc::VisionRecipe r;
    r.mean[0] = std::nextafter(r.mean[0], 1.0F);  // 1 ULP change must change identity
    nc::VisionAdapter a3(c, sha_a(), r);
    CHECK(a1.identity() == a2.identity());
    CHECK(a1.identity() != b1.identity());
    CHECK(a1.identity() != a3.identity());
    CHECK_THROWS(nc::VisionAdapter(c, "short"));
    return true;
}

}  // namespace

int main() {
    if (!test_parse_and_validate()) return 1;
    if (!test_patches_and_framing()) return 1;
    if (!test_projector_and_end_to_end()) return 1;
    if (!test_identity()) return 1;
    std::cout << "nemochonk_vision_tests: PASS\n";
    return 0;
}
