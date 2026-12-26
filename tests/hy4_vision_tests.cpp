// Host unit test for strix::hy4::VisionAdapter (src/hy4/vision/hy4_vision.{hpp,cpp}).
#include "hy4/vision/hy4_vision.hpp"
#include "ops/rope/rope.hpp"
#include "strix/model_data/hy4_1_flash.hpp"
#include "strix/model_data/hy4_flash.hpp"
#include "strix/serve/json.hpp"
#include "strix/vision/encoder.hpp"
#include "strix/vision/image_prompt.hpp"
#include "strix/vision/mrope.hpp"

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

void check_official_checkpoint(const char* label, const std::filesystem::path& cfg_path,
                               const std::filesystem::path& idx_path) {
    if (!std::filesystem::exists(cfg_path)) {
        std::cerr << "FAIL: explicit checkpoint config not found for " << label << ": " << cfg_path << '\n';
        ++failures;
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

void test_hy41_model_data_contract() {
    namespace v40 = strix::model_data::hy4_flash::vision;
    namespace v41 = strix::model_data::hy4_1_flash::vision;
    static_assert(strix::model_data::hy4_1_flash::name == "hy4.1-flash");
    static_assert(v41::depth == v40::depth && v41::depth == 27);
    static_assert(v41::hidden_size == v40::hidden_size && v41::hidden_size == 1152);
    static_assert(v41::num_heads == v40::num_heads && v41::num_heads == 16);
    static_assert(v41::intermediate_size == v40::intermediate_size && v41::intermediate_size == 4304);
    static_assert(v41::hidden_act == v40::hidden_act && v41::hidden_act == "gelu");
    static_assert(v41::patch_size == v40::patch_size && v41::patch_size == 16);
    static_assert(v41::temporal_patch_size == v40::temporal_patch_size && v41::temporal_patch_size == 1);
    static_assert(v41::spatial_merge_size == v40::spatial_merge_size && v41::spatial_merge_size == 2);
    static_assert(v41::num_channels == v40::num_channels && v41::num_channels == 3);
    static_assert(v41::out_hidden_size == v40::out_hidden_size && v41::out_hidden_size == 3072);
    static_assert(v41::min_image_size == v40::min_image_size && v41::min_image_size == 512);
    static_assert(v41::max_image_size == v40::max_image_size && v41::max_image_size == 2048);
    static_assert(v41::max_image_tokens == v40::max_image_tokens && v41::max_image_tokens == 4096);
    static_assert(v41::max_vit_seq_len == v40::max_vit_seq_len && v41::max_vit_seq_len == 16384);
    static_assert(v41::projector_type == v40::projector_type && v41::projector_type == "rmsnorm_mlp_adapter");
    static_assert(v41::interpolate_mode == v40::interpolate_mode && v41::interpolate_mode == "bilinear");
    static_assert(v41::image_start_token_id == v40::image_start_token_id && v41::image_start_token_id == 120118);
    static_assert(v41::image_end_token_id == v40::image_end_token_id && v41::image_end_token_id == 120119);
    static_assert(v41::image_token_id == v40::image_token_id && v41::image_token_id == 120120);
    static_assert(v41::image_newline_token_id == v40::image_newline_token_id && v41::image_newline_token_id == 120121);

    const strix::hy4::VisionConfig cfg;
    CHECK(cfg.layers == static_cast<std::uint32_t>(v41::depth));
    CHECK(cfg.width == static_cast<std::uint32_t>(v41::hidden_size));
    CHECK(cfg.heads == static_cast<std::uint32_t>(v41::num_heads));
    CHECK(cfg.mlp_width == static_cast<std::uint32_t>(v41::intermediate_size));
    CHECK(cfg.out_hidden == static_cast<std::uint32_t>(v41::out_hidden_size));
    CHECK(cfg.patch == static_cast<std::uint32_t>(v41::patch_size));
    CHECK(cfg.merge == static_cast<std::uint32_t>(v41::spatial_merge_size));
    CHECK(cfg.image_token_id == static_cast<std::uint32_t>(v41::image_token_id));

    const strix::hy4::VisionAdapter adapter(cfg, std::string(64, 'e'));
    std::string why;
    CHECK(strix::vision::hip_supported(adapter.config(), &why));
    CHECK(strix::hy4::vision_tensor_specs(cfg).size() == 441U);
    const auto conv_specs = strix::hy4::vision_tensor_specs(cfg, 128U, 4608U, true, true, true);
    CHECK(conv_specs.size() == 441U);
    bool saw_pos = false, saw_p0 = false, saw_p2 = false;
    for (const auto& s : conv_specs) {
        if (s.name == "vit.embeddings.position_embedding.weight") {
            CHECK(s.extents == (std::vector<std::uint64_t>{16385U, 1152U}));
            saw_pos = true;
        } else if (s.name == "vit.perceive.proj.0.weight") {
            CHECK(s.extents == (std::vector<std::uint64_t>{4608U, 1152U, 2U, 2U}));
            saw_p0 = true;
        } else if (s.name == "vit.perceive.proj.2.weight") {
            CHECK(s.extents == (std::vector<std::uint64_t>{3072U, 4608U, 1U, 1U}));
            saw_p2 = true;
        }
    }
    CHECK(saw_pos && saw_p0 && saw_p2);
}

void test_cls_pos_embed_slicing() {
    const auto cfg = tiny_config();
    const std::size_t proj_hidden = 48;
    const std::size_t pos_grid = 4;
    auto src_plain = make_tiny_weights(cfg, pos_grid, proj_hidden, true);
    auto src_cls = src_plain;
    // Prepend a distinct CLS row (all -9.0f) at row 0: adapter must slice [1..G*G] and match plain bitwise.
    auto& pe = src_cls.map.at("vit.embeddings.position_embedding.weight");
    std::vector<float> with_cls(cfg.width, -9.0F);
    with_cls.insert(with_cls.end(), pe.data.begin(), pe.data.end());
    pe.data = std::move(with_cls);
    pe.rows = pos_grid * pos_grid + 1U;

    strix::hy4::VisionRecipe recipe;
    recipe.merge_slot_major = false;
    strix::hy4::VisionAdapter a_plain(cfg, std::string(64, '7'), recipe);
    strix::hy4::VisionAdapter a_cls(cfg, std::string(64, '7'), recipe);
    strix::vision::EncoderWeights w_plain, w_cls;
    a_plain.bind(src_plain, w_plain);
    a_cls.bind(src_cls, w_cls);
    CHECK(!a_plain.pos_has_cls() && a_cls.pos_has_cls());
    CHECK(a_plain.pos_grid() == pos_grid && a_cls.pos_grid() == pos_grid);
    CHECK(w_cls.pos_embed.rows == pos_grid * pos_grid && w_cls.pos_embed.cols == cfg.width);
    for (std::size_t i = 0; i < w_plain.pos_embed.size(); ++i)
        CHECK(w_cls.pos_embed.at(i) == w_plain.pos_embed.at(i));
    CHECK(a_plain.identity() != a_cls.identity());
}

void test_official_config(int argc, char** argv) {
    if (argc <= 1) {
        std::cout << "skip official config check (pass checkpoint dir or config.json on CLI)\n";
        return;
    }
    for (int i = 1; i < argc; ++i) {
        const std::filesystem::path arg(argv[i]);
        const std::filesystem::path cfg_path = std::filesystem::is_directory(arg) ? (arg / "config.json") : arg;
        const std::filesystem::path idx_path = cfg_path.parent_path() / "model.safetensors.index.json";
        check_official_checkpoint(argv[i], cfg_path, idx_path);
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

void check_hy4_size_case(const strix::hy4::VisionAdapter& adapter, int w, int h, bool must_succeed) {
    const std::uint32_t max_rows = adapter.resize().max_rows;
    CHECK(max_rows > 0U && max_rows <= strix::session::kEmbedMaxRows);
    bool target_threw = false;
    strix::vision::Size sz{};
    try {
        sz = adapter.target(w, h);
    } catch (const std::invalid_argument&) {
        target_threw = true;
    }
    if (target_threw) {
        CHECK(!must_succeed);
        CHECK(throws_invalid([&] { (void)adapter.rows_for_size(w, h); }));
        return;
    }
    const std::uint64_t est = adapter.rows_for_size(w, h);
    CHECK(est > 0U);
    CHECK(est <= max_rows);
    CHECK(est <= strix::session::kEmbedMaxRows);

    const auto patch = adapter.model().patch;
    strix::vision::PatchGrid grid;
    grid.grid_h = static_cast<unsigned>(sz.height / static_cast<int>(patch));
    grid.grid_w = static_cast<unsigned>(sz.width / static_cast<int>(patch));
    grid.rows = grid.grid_h * grid.grid_w;
    const auto lay = adapter.layout(grid);
    CHECK(est == lay.rows());
    CHECK(lay.rows() <= max_rows);
}

void test_highres_size_table() {
    const strix::hy4::VisionConfig cfg;  // default official Hy4 geometry: max_image_tokens=4096, max_image_size=2048
    CHECK(cfg.max_span_rows() == 8192U);
    CHECK(cfg.max_span_rows() <= strix::session::kEmbedMaxRows);

    for (bool row_newlines : {true, false}) {
        strix::hy4::VisionRecipe recipe;
        recipe.row_newlines = row_newlines;
        const strix::hy4::VisionAdapter adapter(cfg, std::string(64, 'b'), recipe);
        CHECK(adapter.resize().max_rows == 8192U);

        // Regression checks for the exact reported portrait cases (previously failed 4,160 cap).
        const auto p4k = adapter.target(2160, 3840);
        CHECK(p4k.width == 1536 && p4k.height == 2720);  // 48 x 85 cells
        CHECK(adapter.rows_for_size(2160, 3840) == (row_newlines ? 4165U : 4080U));
        CHECK(adapter.rows_for_size(2160, 3840) <= adapter.resize().max_rows);

        const auto p1x4 = adapter.target(1024, 4096);
        CHECK(p1x4.width == 1024 && p1x4.height == 4096);  // 32 x 128 cells
        CHECK(adapter.rows_for_size(1024, 4096) == (row_newlines ? 4224U : 4096U));
        CHECK(adapter.rows_for_size(1024, 4096) <= adapter.resize().max_rows);

        // Worst-case 1-column portrait hitting max_image_tokens cells (1 x 4096 -> 8192 rows with newlines).
        CHECK(adapter.rows_for_size(32, 131072) == (row_newlines ? 8192U : 4096U));
        CHECK(adapter.rows_for_size(32, 131072) <= adapter.resize().max_rows);

        struct Case {
            int w, h;
            bool must_succeed;
        };
        const Case cases[] = {
            {1024, 1024, true},
            {2048, 2048, true},
            {3840, 2160, true},
            {2160, 3840, true},
            {4096, 4096, true},
            {1024, 4096, true},
            {4096, 1024, true},
            // 1:4 and 4:1 aspect ratios
            {512, 2048, true},
            {2048, 512, true},
            {2048, 8192, true},
            {8192, 2048, true},
            // Extreme 1:200 and 200:1 aspect ratios across pixel scales
            {1, 200, false},
            {200, 1, false},
            {16, 3200, false},
            {3200, 16, false},
            {32, 6400, false},
            {6400, 32, false},
            {100, 20000, false},
            {20000, 100, false},
            {200, 40000, false},
            {40000, 200, false},
            // Worst-case single-column and over-token refusal
            {32, 131072, true},
            {1, 200000, false},
            {64, 1000000, false},
        };
        for (const auto& c : cases) check_hy4_size_case(adapter, c.w, c.h, c.must_succeed);
    }

    // End-to-end patches() -> layout() check on 4K portrait and 1024x4096.
    {
        const strix::hy4::VisionAdapter adapter(cfg, std::string(64, 'c'));
        for (const auto [w, h] : std::array<std::pair<int, int>, 2>{{{2160, 3840}, {1024, 4096}}}) {
            strix::vision::Image img;
            img.width = w;
            img.height = h;
            img.rgb.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3U, 128U);
            const auto grid = adapter.patches(img);
            const auto lay = adapter.layout(grid);
            CHECK(adapter.rows_for_size(w, h) == lay.rows());
            CHECK(lay.rows() <= adapter.resize().max_rows);
            CHECK(lay.rows() <= strix::session::kEmbedMaxRows);
        }
    }

    // 14-bit kEmbedMaxRows (16,384) clamp check: when max_image_tokens == 16384, max_span_rows() clamps to
    // kEmbedMaxRows and grids whose cells + newlines would exceed 16,384 are cleanly refused with invalid_argument.
    {
        strix::hy4::VisionConfig wide = cfg;
        wide.max_image_size = 4096;
        wide.max_image_tokens = strix::session::kEmbedMaxRows;
        CHECK(wide.max_span_rows() == strix::session::kEmbedMaxRows);

        strix::hy4::VisionRecipe with_nl;
        with_nl.row_newlines = true;
        const strix::hy4::VisionAdapter adapter_nl(wide, std::string(64, 'd'), with_nl);
        CHECK(adapter_nl.resize().max_rows == strix::session::kEmbedMaxRows);
        // 4096x4096 -> 128x128 cells -> 16384 + 128 = 16512 > 16384: must refuse cleanly, never overflow.
        CHECK(throws_invalid([&] { (void)adapter_nl.target(4096, 4096); }));
        CHECK(throws_invalid([&] { (void)adapter_nl.rows_for_size(4096, 4096); }));
        strix::vision::PatchGrid over_grid;
        over_grid.grid_h = 256;
        over_grid.grid_w = 256;
        over_grid.rows = 256U * 256U;
        CHECK(throws_invalid([&] { (void)adapter_nl.layout(over_grid); }));
        check_hy4_size_case(adapter_nl, 2048, 2048, true);

        strix::hy4::VisionRecipe no_nl;
        no_nl.row_newlines = false;
        const strix::hy4::VisionAdapter adapter_no_nl(wide, std::string(64, 'd'), no_nl);
        CHECK(adapter_no_nl.rows_for_size(4096, 4096) == strix::session::kEmbedMaxRows);
        check_hy4_size_case(adapter_no_nl, 4096, 4096, true);
    }
}

void test_mrope_split_tables_and_indexer_groups() {
    const strix::hy4::VisionConfig cfg;
    const auto axis = strix::hy4::mrope_axis(cfg);
    // Verify [12, 10, 10] interleaved distribution across 32 pairs.
    std::array<unsigned, 3> counts{0U, 0U, 0U};
    for (unsigned j = 0; j < 32U; ++j) {
        CHECK(axis[j] < 3U);
        ++counts[axis[j]];
    }
    CHECK(counts == (std::array<unsigned, 3>{12U, 10U, 10U}));
    CHECK(axis[0] == 0U && axis[1] == 1U && axis[2] == 2U && axis[30] == 0U && axis[31] == 0U);

    // Build a synthetic prompt: 3 text tokens + 2x2 merged image with row newlines (6 rows: (0,0),(0,1),(0,2),(1,0),(1,1),(1,2)) + 5 text tokens = 14 tokens.
    strix::vision::SpanLayout lay;
    for (unsigned r = 0; r < 2U; ++r) {
        for (unsigned c = 0; c < 2U; ++c) {
            lay.role.push_back(strix::vision::SpanLayout::Role::image);
            lay.lm_pos.push_back({0U, r, c});
        }
        lay.role.push_back(strix::vision::SpanLayout::Role::newline);
        lay.lm_pos.push_back({0U, r, 2U});
    }
    const std::array<strix::vision::MropeSpan, 1> spans{{{3U, &lay}}};
    const auto mp = strix::vision::mrope_positions(14U, spans);
    // base=3, top=2 -> next after image = 6, then 5 text tokens -> next = 11, delta = 11 - 14 = -3.
    CHECK(mp.next == 11 && mp.delta == -3);
    auto kv = strix::vision::mrope_kv_aligned(mp);
    for (std::int64_t p = 14; p < 24; ++p) kv.push_back({p, p, p});

    // native_from = 9 (first text token after image: pos[9] == {9, 9, 9}).
    // Indexer group ratio = 4 -> group g=2 covers rows [8..11] and rotates at row 4*2 = 8 < 9,
    // so override_until(4) rounds 9 up to 12! Group g=3 starts at 12 >= 9 (pure native 1D).
    strix::vision::ImagePromptPlan plan;
    plan.width = 4;
    plan.token = cfg.image_token_id;
    plan.spans.push_back({3U, 6U, 0U});
    plan.positions = kv;
    CHECK(plan.native_from() == 9U);
    CHECK(plan.override_until(4U) == 12U);

    // Build native BF16-rounded split tables (theta = 1e7 indexed, 1e4 sliding) and gather M-RoPE split tables.
    for (float theta : {10000000.0F, 10000.0F}) {
        constexpr std::uint32_t kCtx = 24U;
        std::vector<float> ncos(std::size_t{kCtx} * 32U), nsin(std::size_t{kCtx} * 32U);
        strix::ops::rope::build_native_table(theta, 32U, 0U, kCtx, strix::ops::rope::Round::bf16, ncos.data(), nsin.data());

        std::vector<float> mcos(std::size_t{kCtx} * 32U), msin(std::size_t{kCtx} * 32U);
        strix::vision::mrope_gather_split_rows<32>(ncos, nsin, kv, axis, mcos, msin);

        // 1. Every position p >= native_from() (9..23) MUST be bit-identical to native 1D.
        for (std::size_t p = plan.native_from(); p < kCtx; ++p) {
            for (std::size_t j = 0; j < 32U; ++j) {
                CHECK(mcos[p * 32U + j] == ncos[p * 32U + j]);
                CHECK(msin[p * 32U + j] == nsin[p * 32U + j]);
            }
        }
        // 2. Group g=2 rotates at row 8 (last image row: lm_pos=(0,1,2) -> base=3 -> (3,4,5) -> kv-aligned (6,7,8)).
        //    Its 32 pairs must pull from native rows 6 (t), 7 (h), 8 (w) per axis[j].
        for (std::size_t j = 0; j < 32U; ++j) {
            const std::size_t expected_pos = static_cast<std::size_t>(kv[8][axis[j]]);
            CHECK(mcos[8U * 32U + j] == ncos[expected_pos * 32U + j]);
            CHECK(msin[8U * 32U + j] == nsin[expected_pos * 32U + j]);
        }
        // 3. Group g=3 rotates at row 12 == override_until(4): bit-identical to native row 12.
        for (std::size_t j = 0; j < 32U; ++j) {
            CHECK(mcos[12U * 32U + j] == ncos[12U * 32U + j]);
            CHECK(msin[12U * 32U + j] == nsin[12U * 32U + j]);
        }
        // 4. Text-only prompt (all axes equal {p, p, p}): entire table bit-identical to native 1D.
        std::vector<std::array<std::int64_t, 3>> text_kv(kCtx);
        for (std::size_t p = 0; p < kCtx; ++p) text_kv[p] = {static_cast<std::int64_t>(p), static_cast<std::int64_t>(p), static_cast<std::int64_t>(p)};
        std::vector<float> tcos(ncos.size()), tsin(nsin.size());
        strix::vision::mrope_gather_split_rows<32>(ncos, nsin, text_kv, axis, tcos, tsin);
        CHECK(tcos == ncos && tsin == nsin);
    }
}

}  // namespace

int main(int argc, char** argv) {
    test_hy41_model_data_contract();
    test_official_config(argc, argv);
    test_refusals();
    test_synthetic_tower(false, true);
    test_synthetic_tower(true, false);
    test_cls_pos_embed_slicing();
    test_highres_size_table();
    test_mrope_split_tables_and_indexer_groups();
    if (failures == 0) {
        std::cout << "hy4-vision tests PASS\n";
        return 0;
    }
    std::cerr << "hy4-vision tests FAILED (" << failures << ")\n";
    return 1;
}
