// Host unit test for strix::hy4::VisionAdapter (src/hy4/vision/hy4_vision.{hpp,cpp}).
#include "hy4/vision/hy4_vision.hpp"
#include "strix/serve/json.hpp"
#include "strix/vision/encoder.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;
#define CHECK(cond)                                                                          \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond << '\n';       \
            ++failures;                                                                      \
        }                                                                                    \
    } while (0)

std::string read_file(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

struct MemSource final : strix::vision::WeightSource {
    struct Entry {
        std::vector<float> data;
        std::size_t rows = 0, cols = 0;
    };
    std::map<std::string, Entry, std::less<>> map;
    void add(const std::string& name, std::size_t rows, std::size_t cols, float base) {
        Entry e;
        e.rows = rows;
        e.cols = cols;
        e.data.resize(rows * cols);
        for (std::size_t i = 0; i < e.data.size(); ++i) {
            e.data[i] = base + 0.01F * static_cast<float>((static_cast<int>(i % 17U) - 8));
        }
        map.emplace(name, std::move(e));
    }
    bool has(std::string_view name) const override { return map.find(name) != map.end(); }
    strix::vision::Tensor tensor(std::string_view name) override {
        auto it = map.find(name);
        if (it == map.end()) throw std::out_of_range(std::string(name));
        return {it->second.data.data(), strix::vision::Tensor::Type::f32, it->second.rows, it->second.cols};
    }
};

bool throws_invalid(const std::function<void()>& fn) {
    try {
        fn();
        return false;
    } catch (const std::invalid_argument&) {
        return true;
    }
}

strix::hy4::VisionConfig tiny_config() {
    strix::hy4::VisionConfig c;
    c.layers = 2;
    c.width = 16;
    c.heads = 2;
    c.kv_heads = 2;
    c.mlp_width = 32;
    c.out_hidden = 24;
    c.text_hidden = 24;
    c.vocab_size = 120832;
    c.patch = 4;
    c.merge = 2;
    c.temporal = 1;
    c.channels = 3;
    c.min_image_size = 8;
    c.max_image_size = 32;
    c.max_image_tokens = 16;
    c.default_pos_grid = 4;
    return c;
}

MemSource make_tiny_weights(const strix::hy4::VisionConfig& c, std::size_t pos_grid, std::size_t proj_hidden,
                            bool norm_pre_merge) {
    MemSource src;
    const std::size_t W = c.width, M = c.mlp_width, MD = c.merged_width(), O = c.out_hidden;
    const std::size_t PD = std::size_t{c.channels} * c.temporal * c.patch * c.patch;
    src.add("vit.embeddings.patch_embedding.weight", W, PD, 0.05F);
    src.add("vit.embeddings.patch_embedding.bias", W, 1, 0.01F);
    src.add("vit.embeddings.position_embedding.weight", pos_grid * pos_grid, W, 0.02F);
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const std::string p = "vit.layers." + std::to_string(l) + ".";
        src.add(p + "input_layernorm.weight", W, 1, 1.0F);
        src.add(p + "input_layernorm.bias", W, 1, 0.0F);
        src.add(p + "post_attention_layernorm.weight", W, 1, 1.0F);
        src.add(p + "post_attention_layernorm.bias", W, 1, 0.0F);
        for (const char* qkv : {"q_proj", "k_proj", "v_proj", "o_proj"}) {
            src.add(p + "self_attn." + qkv + ".weight", W, W, 0.03F);
            src.add(p + "self_attn." + qkv + ".bias", W, 1, 0.01F);
        }
        src.add(p + "mlp.dense_h_to_4h.weight", M, W, 0.02F);
        src.add(p + "mlp.dense_h_to_4h.bias", M, 1, 0.01F);
        src.add(p + "mlp.dense_4h_to_h.weight", W, M, 0.02F);
        src.add(p + "mlp.dense_4h_to_h.bias", W, 1, 0.01F);
    }
    src.add("vit.perceive.norm.weight", norm_pre_merge ? W : MD, 1, 1.0F);
    src.add("vit.perceive.proj.0.weight", proj_hidden, MD, 0.04F);
    src.add("vit.perceive.proj.0.bias", proj_hidden, 1, 0.02F);
    src.add("vit.perceive.proj.2.weight", O, proj_hidden, 0.05F);
    src.add("vit.perceive.proj.2.bias", O, 1, 0.03F);
    src.add("vit.perceive.image_newline", O, 1, 0.25F);
    return src;
}

std::vector<double> direct_project_f64(const strix::vision::EncoderOutput& h, const strix::vision::PatchGrid& g,
                                       const strix::hy4::VisionConfig& c, MemSource& src, bool norm_pre_merge,
                                       bool row_newlines, std::size_t proj_hidden) {
    const std::size_t W = c.width, cell = c.merge * c.merge, MD = cell * W, O = c.out_hidden;
    const std::size_t mh = g.grid_h / c.merge, mw = g.grid_w / c.merge, T = mh * mw;
    const auto& nw = src.map.at("vit.perceive.norm.weight").data;
    const auto& w0 = src.map.at("vit.perceive.proj.0.weight").data;
    const auto& b0 = src.map.at("vit.perceive.proj.0.bias").data;
    const auto& w2 = src.map.at("vit.perceive.proj.2.weight").data;
    const auto& b2 = src.map.at("vit.perceive.proj.2.bias").data;
    const auto& nl = src.map.at("vit.perceive.image_newline").data;

    auto rms = [&](const std::vector<double>& x, std::size_t rows, std::size_t n) {
        std::vector<double> y(rows * n);
        for (std::size_t r = 0; r < rows; ++r) {
            double sq = 0.0;
            for (std::size_t i = 0; i < n; ++i) sq += x[r * n + i] * x[r * n + i];
            const double inv = 1.0 / std::sqrt(sq / static_cast<double>(n) + static_cast<double>(c.rms_norm_eps));
            for (std::size_t i = 0; i < n; ++i) y[r * n + i] = x[r * n + i] * inv * nw[i];
        }
        return y;
    };

    std::vector<double> patches(h.hidden.begin(), h.hidden.end());
    if (norm_pre_merge) patches = rms(patches, h.rows, W);

    std::vector<double> merged(T * MD);
    for (std::size_t t = 0; t < T; ++t)
        for (std::size_t s = 0; s < cell; ++s)
            for (std::size_t k = 0; k < W; ++k) merged[t * MD + s * W + k] = patches[(t * cell + s) * W + k];
    if (!norm_pre_merge) merged = rms(merged, T, MD);

    std::vector<double> mid(T * proj_hidden);
    for (std::size_t t = 0; t < T; ++t)
        for (std::size_t o = 0; o < proj_hidden; ++o) {
            double acc = 0.0;
            for (std::size_t k = 0; k < MD; ++k) acc += merged[t * MD + k] * w0[o * MD + k];
            const double v = acc + b0[o];
            mid[t * proj_hidden + o] = 0.5 * v * (1.0 + std::erf(v * 0.70710678118654752440));
        }

    std::vector<double> proj(T * O);
    for (std::size_t t = 0; t < T; ++t)
        for (std::size_t o = 0; o < O; ++o) {
            double acc = 0.0;
            for (std::size_t k = 0; k < proj_hidden; ++k) acc += mid[t * proj_hidden + k] * w2[o * proj_hidden + k];
            proj[t * O + o] = acc + b2[o];
        }

    if (!row_newlines) return proj;
    std::vector<double> out;
    for (std::size_t r = 0; r < mh; ++r) {
        for (std::size_t col = 0; col < mw; ++col) {
            const std::size_t t = r * mw + col;
            out.insert(out.end(), proj.begin() + static_cast<std::ptrdiff_t>(t * O),
                       proj.begin() + static_cast<std::ptrdiff_t>((t + 1) * O));
        }
        for (std::size_t o = 0; o < O; ++o) out.push_back(nl[o]);
    }
    return out;
}

void test_official_config() {
    const std::filesystem::path cfg_path = "D:/models/hy4-flash-official/config.json";
    if (!std::filesystem::exists(cfg_path)) {
        std::cout << "skip official config check (not present)\n";
        return;
    }
    const auto cfg = strix::hy4::parse_vision_config(read_file(cfg_path));
    CHECK(cfg.layers == 27U);
    CHECK(cfg.width == 1152U);
    CHECK(cfg.heads == 16U);
    CHECK(cfg.head_dim() == 72U);
    CHECK(cfg.mlp_width == 4304U);
    CHECK(cfg.out_hidden == 3072U);
    CHECK(cfg.patch == 16U);
    CHECK(cfg.merge == 2U);
    CHECK(cfg.min_image_size == 512U);
    CHECK(cfg.max_image_size == 2048U);
    CHECK(cfg.max_image_tokens == 4096U);
    CHECK(cfg.image_start_token_id == 120118U);
    CHECK(cfg.image_end_token_id == 120119U);
    CHECK(cfg.image_token_id == 120120U);
    CHECK(cfg.image_newline_token_id == 120121U);
    CHECK(cfg.mrope_section == (std::array<std::uint32_t, 3>{12U, 10U, 10U}));
    CHECK(cfg.mrope_interleaved);
    CHECK(cfg.patch_bias);
    CHECK(cfg.remove_prenorm);
    CHECK(cfg.perceive_pre_norm && !cfg.perceive_post_norm);

    const auto specs = strix::hy4::vision_tensor_specs(cfg);
    CHECK(specs.size() == 441U);

    const strix::hy4::VisionAdapter adapter(cfg, std::string(64, 'a'));
    std::string why;
    CHECK(strix::vision::hip_supported(adapter.config(), &why));
    CHECK(adapter.device_options().host_projector);

    const std::filesystem::path idx_path = "D:/models/hy4-flash-official/model.safetensors.index.json";
    if (std::filesystem::exists(idx_path)) {
        const auto idx = strix::serve::parse_json_unique(read_file(idx_path), 4U << 20U, 200000U);
        const auto* wm = idx.find("weight_map");
        CHECK(wm && wm->is_object());
        if (wm && wm->is_object()) {
            std::set<std::string> spec_names;
            for (const auto& s : specs) spec_names.insert(s.name);
            std::set<std::string> vit_names;
            for (const auto& [k, v] : wm->as_object()) {
                (void)v;
                if (k.rfind("vit.", 0) == 0) vit_names.insert(k);
            }
            CHECK(vit_names == spec_names);
        }
    }
}

void test_refusals() {
    CHECK(throws_invalid([] { (void)strix::hy4::parse_vision_config(R"({"model_type":"other","vision_config":{}})"); }));
    CHECK(throws_invalid([] {
        (void)strix::hy4::parse_vision_config(
            R"({"model_type":"hy_v4_flash","vision_config":{"model_type":"hy_v4_flash","num_hidden_layers":27,"hidden_size":1152,"num_attention_heads":16,"intermediate_size":4304,"out_hidden_size":3072,"text_hidden_size":2048,"patch_size":16}})");
    }));
    CHECK(throws_invalid([] {
        (void)strix::hy4::parse_vision_config(
            R"({"model_type":"hy_v4_flash","vision_config":{"model_type":"hy_v4_flash","num_hidden_layers":27,"hidden_size":1152,"num_attention_heads":16,"intermediate_size":4304,"out_hidden_size":3072,"patch_size":16},"text_config":{"hidden_size":3072,"qk_rope_head_dim":64,"rope_parameters":{"sliding_attention":{"mrope_section":[10,10,10]}}}})");
    }));
}

void test_synthetic_tower(bool norm_pre_merge, bool row_newlines) {
    const auto cfg = tiny_config();
    const std::size_t proj_hidden = 48;
    const std::size_t pos_grid = 4;
    auto src = make_tiny_weights(cfg, pos_grid, proj_hidden, norm_pre_merge);
    strix::hy4::VisionRecipe recipe;
    recipe.row_newlines = row_newlines;
    strix::hy4::VisionAdapter adapter(cfg, std::string(64, '1'), recipe);
    strix::vision::EncoderWeights weights;
    adapter.bind(src, weights);
    CHECK(adapter.bound());
    CHECK(adapter.pos_grid() == pos_grid);
    CHECK(adapter.proj_hidden() == proj_hidden);
    CHECK(adapter.norm_pre_merge() == norm_pre_merge);
    CHECK(adapter.projector_linears().size() == 2U);

    strix::vision::Image img;
    img.width = 16;
    img.height = 8;
    img.rgb.resize(static_cast<std::size_t>(img.width) * img.height * 3U);
    for (std::size_t i = 0; i < img.rgb.size(); ++i) img.rgb[i] = static_cast<std::uint8_t>((i * 37U) & 0xFFU);

    const auto grid = adapter.patches(img);
    CHECK(grid.grid_h == 2U && grid.grid_w == 4U && grid.rows == 8U);
    CHECK(adapter.rows_for_size(img.width, img.height) == adapter.layout(grid).rows());

    strix::vision::ReferenceEncoder enc(adapter.config(), weights);
    const auto pos = adapter.positions(adapter.config(), weights, grid);
    auto hidden = enc.encode(grid, pos);
    strix::vision::ProjectedRows projected;
    adapter.project(hidden, grid, enc, projected);
    const auto f32 = adapter.project_f32(hidden, grid, enc);
    const auto ref = direct_project_f64(hidden, grid, cfg, src, norm_pre_merge, row_newlines, proj_hidden);
    CHECK(f32.size() == ref.size());
    double max_err = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::abs(f32[i] - ref[i]));
    CHECK(max_err < 1e-5);

    const auto lay = adapter.layout(grid);
    CHECK(lay.rows() == projected.rows);
    CHECK(lay.real_token_id == cfg.image_token_id);
    CHECK(lay.grid_h == 1U && lay.grid_w == 2U);
    if (row_newlines) {
        CHECK(lay.rows() == 3U);
        CHECK(lay.role[0] == strix::vision::SpanLayout::Role::image);
        CHECK(lay.role[1] == strix::vision::SpanLayout::Role::image);
        CHECK(lay.role[2] == strix::vision::SpanLayout::Role::newline);
    } else {
        CHECK(lay.rows() == 2U);
    }

    // Identity sensitivity.
    auto r2 = recipe;
    r2.row_newlines = !row_newlines;
    strix::hy4::VisionAdapter a2(cfg, std::string(64, '1'), r2);
    CHECK(adapter.identity() != a2.identity());
    strix::hy4::VisionAdapter a3(cfg, std::string(64, '2'), recipe);
    CHECK(adapter.identity() != a3.identity());
}

}  // namespace

int main() {
    test_official_config();
    test_refusals();
    test_synthetic_tower(false, true);
    test_synthetic_tower(true, false);
    if (failures == 0) {
        std::cout << "hy4-vision tests PASS\n";
        return 0;
    }
    std::cerr << "hy4-vision tests FAILED (" << failures << ")\n";
    return 1;
}
