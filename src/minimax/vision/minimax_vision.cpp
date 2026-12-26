#include "minimax/vision/minimax_vision.hpp"

#include "strix/serve/json.hpp"
#include "strix/weight/typed_slice.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::minimax {
namespace {

using sv_json = strix::serve::Json;

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument("minimax vision: " + what); }
void require(bool ok, const std::string& what) {
    if (!ok) bad(what);
}

const sv_json& req_obj(const sv_json& obj, const char* key) {
    const sv_json* v = obj.find(key);
    require(v != nullptr && v->is_object(), std::string("missing or non-object key ") + key);
    return *v;
}

std::uint32_t req_u32(const sv_json& obj, const char* key) {
    const sv_json* v = obj.find(key);
    require(v != nullptr && v->is_number(), std::string("missing or non-numeric key ") + key);
    const double d = v->as_double();
    require(std::isfinite(d) && d >= 0.0 && d <= static_cast<double>(std::numeric_limits<std::uint32_t>::max()) &&
                std::floor(d) == d,
            std::string("out-of-range integer key ") + key);
    return static_cast<std::uint32_t>(d);
}

std::uint32_t opt_u32(const sv_json& obj, const char* key, std::uint32_t fallback) {
    const sv_json* v = obj.find(key);
    if (!v || v->is_null()) return fallback;
    return req_u32(obj, key);
}

float opt_f32(const sv_json& obj, const char* key, float fallback) {
    const sv_json* v = obj.find(key);
    if (!v || v->is_null()) return fallback;
    require(v->is_number(), std::string("non-numeric key ") + key);
    const double d = v->as_double();
    require(std::isfinite(d), std::string("non-finite key ") + key);
    return static_cast<float>(d);
}

std::string opt_str(const sv_json& obj, const char* key, std::string_view fallback) {
    const sv_json* v = obj.find(key);
    if (!v || v->is_null()) return std::string(fallback);
    require(v->is_string(), std::string("non-string key ") + key);
    return v->as_string();
}

std::array<float, 3> req_rgb(const sv_json& obj, const char* key) {
    const sv_json* v = obj.find(key);
    require(v != nullptr && v->is_array() && v->size() == 3, std::string("expected 3-element array for ") + key);
    std::array<float, 3> out{};
    for (std::size_t i = 0; i < 3; ++i) {
        const auto& el = v->as_array()[i];
        require(el.is_number() && std::isfinite(el.as_double()), std::string("non-finite element in ") + key);
        out[i] = static_cast<float>(el.as_double());
    }
    return out;
}

vision::Activation parse_projector_act(std::string_view name) {
    if (name == "gelu") return vision::Activation::gelu;
    if (name == "gelu_pytorch_tanh" || name == "gelu_tanh") return vision::Activation::gelu_tanh;
    if (name == "silu") return vision::Activation::silu;
    bad("unsupported projector activation: " + std::string(name));
}

vision::EncoderConfig::Mlp parse_mlp_act(std::string_view name) {
    if (name == "gelu") return vision::EncoderConfig::Mlp::gelu;
    if (name == "gelu_pytorch_tanh" || name == "gelu_tanh") return vision::EncoderConfig::Mlp::gelu_tanh;
    if (name == "silu" || name == "swiglu") return vision::EncoderConfig::Mlp::swiglu;
    bad("unsupported vision MLP activation: " + std::string(name));
}

const char* filter_name(vision::Filter f) {
    switch (f) {
        case vision::Filter::bilinear: return "bilinear";
        case vision::Filter::bicubic: return "bicubic";
        case vision::Filter::lanczos: return "lanczos";
    }
    return "?";
}

const char* act_name(vision::Activation a) {
    switch (a) {
        case vision::Activation::gelu: return "gelu";
        case vision::Activation::gelu_tanh: return "gelu_tanh";
        case vision::Activation::silu: return "silu";
    }
    return "?";
}

void copy_values(const vision::Tensor& t, float* dst) {
    for (std::size_t i = 0; i < t.size(); ++i) dst[i] = t.at(i);
}

void expect_shape(const vision::Tensor& t, std::size_t rows, std::size_t cols, const char* name) {
    require(static_cast<bool>(t) && t.rows == rows && t.cols == cols,
            std::string("tensor shape of ") + name + " differs from the configuration");
}

void validate_config(const VisionConfig& c) {
    require(c.layers > 0 && c.width > 0 && c.heads > 0 && c.mlp_width > 0, "empty tower dimensions");
    require(c.width % c.heads == 0, "vision width must divide evenly by num_attention_heads");
    require(c.patch > 0 && c.temporal > 0 && c.merge > 0 && c.channels == 3, "invalid patch / temporal / merge / channel geometry");
    require(c.projection > 0, "projection_dim must be positive");
    require(std::isfinite(c.eps) && c.eps > 0.0F && c.eps < 1e-2F, "layer_norm_eps is out of range");
    require(std::isfinite(c.rope_theta) && c.rope_theta > 1.0F, "rope_theta is out of range");
    require(c.min_pixels >= c.cell_pixels() && c.min_pixels <= c.max_pixels, "min_pixels / max_pixels are out of range");
    require(c.max_image_tokens() > 0 && c.max_image_tokens() <= 16384U, "max_pixels yields an unsupported token count");
    require(std::isfinite(c.max_aspect) && c.max_aspect >= 0.0F, "max_aspect is out of range");
    for (std::size_t i = 0; i < 3; ++i)
        require(std::isfinite(c.mean[i]) && std::isfinite(c.stddev[i]) && c.stddev[i] > 0.0F, "image mean / std is out of range");
}

std::string tower_prefix() { return "vision_tower.vision_model."; }
std::string layer_prefix(std::uint32_t l) { return tower_prefix() + "encoder.layers." + std::to_string(l) + "."; }

}  // namespace

VisionConfig parse_vision_spec(std::string_view config_json_text, std::string_view preprocessor_json_text) {
    const sv_json root = strix::serve::parse_json(config_json_text);
    require(root.is_object(), "config.json must be a JSON object");

    const std::string model_type = opt_str(root, "model_type", "");
    require(model_type == "minimax_m3_vl" || model_type == "minimax_m2_vl",
            "unsupported model_type: " + model_type);

    const sv_json& vc = req_obj(root, "vision_config");
    VisionConfig c;
    c.width = req_u32(vc, "hidden_size");
    c.heads = req_u32(vc, "num_attention_heads");
    c.layers = req_u32(vc, "num_hidden_layers");
    c.mlp_width = req_u32(vc, "intermediate_size");
    c.patch = req_u32(vc, "patch_size");
    c.image_size = opt_u32(vc, "image_size", c.image_size);
    c.projection = req_u32(vc, "projection_dim");
    c.channels = opt_u32(vc, "num_channels", 3U);
    c.eps = opt_f32(vc, "layer_norm_eps", 1e-5F);
    c.rope_theta = opt_f32(vc, "rope_theta", 10000.0F);
    c.mlp_act = parse_mlp_act(opt_str(vc, "hidden_act", "gelu"));

    const std::string pos_type = opt_str(vc, "position_embedding_type", "rope");
    require(pos_type == "rope", "unsupported position_embedding_type: " + pos_type);

    const sv_json* comp = vc.find("img_token_compression_config");
    if (!comp || !comp->is_object()) comp = root.find("img_token_compression_config");
    if (comp && comp->is_object()) {
        const std::string method = opt_str(*comp, "image_token_compression_method", "patch_merge");
        require(method == "patch_merge", "unsupported image_token_compression_method: " + method);
        c.merge = opt_u32(*comp, "spatial_merge_size", c.merge);
        c.temporal = opt_u32(*comp, "temporal_patch_size", c.temporal);
    }

    c.image_seq_length = opt_u32(root, "image_seq_length", c.image_seq_length);
    c.image_token_id = opt_u32(root, "image_token_index", kImageTokenId);
    c.video_token_id = opt_u32(root, "video_token_index", kVideoTokenId);
    if (const sv_json* proj_bias = root.find("multimodal_projector_bias"); proj_bias && !proj_bias->is_null()) {
        require(proj_bias->is_bool(), "multimodal_projector_bias must be boolean");
        c.projector_bias = proj_bias->as_bool();
    }
    c.projector_act = parse_projector_act(opt_str(root, "projector_hidden_act", "gelu"));
    if (const sv_json* proj_hidden = root.find("projector_hidden_size"); proj_hidden && !proj_hidden->is_null()) {
        const std::uint32_t ph = req_u32(root, "projector_hidden_size");
        require(ph == c.projection, "projector_hidden_size differs from vision_config.projection_dim");
    }
    if (const sv_json* text = root.find("text_config"); text && text->is_object()) {
        const std::uint32_t text_hidden = opt_u32(*text, "hidden_size", c.projection);
        require(text_hidden == c.projection, "vision projection_dim differs from text_config.hidden_size");
    }

    // Derive default pixel bounds from image_size and cell = patch * merge when not overridden.
    const std::uint64_t cell = c.cell();
    c.min_pixels = 4ULL * cell * cell;
    c.max_pixels = std::uint64_t{c.image_size} * c.image_size;

    if (!preprocessor_json_text.empty()) {
        const sv_json pp = strix::serve::parse_json(preprocessor_json_text);
        require(pp.is_object(), "preprocessor_config.json must be a JSON object");
        if (pp.find("image_mean")) c.mean = req_rgb(pp, "image_mean");
        if (pp.find("image_std")) c.stddev = req_rgb(pp, "image_std");
        if (const sv_json* sz = pp.find("size"); sz && sz->is_array() && sz->size() == 2) {
            const auto h = static_cast<std::uint64_t>(sz->as_array()[0].as_double());
            const auto w = static_cast<std::uint64_t>(sz->as_array()[1].as_double());
            if (h > 0 && w > 0) c.max_pixels = h * w;
        }
    }

    validate_config(c);
    return c;
}

void require_vision_matches_language(const VisionConfig& vision, std::uint32_t hidden, std::uint32_t vocab,
                                     std::uint32_t image_token_id) {
    validate_config(vision);
    require(vision.projection == hidden, "vision projection width differs from language hidden size");
    require(vision.image_token_id == image_token_id, "vision image_token_index differs from language model token id");
    require(vision.image_token_id < vocab && vision.video_token_id < vocab,
            "vision special token id lies outside language vocabulary");
}

std::vector<weight::TensorSpec> vision_tower_tensor_specs(const VisionConfig& cfg, std::string_view wire_dtype,
                                                          bool patch_embedding_2d) {
    validate_config(cfg);
    const std::uint64_t W = cfg.width, M = cfg.mlp_width, P = cfg.patch, T = cfg.temporal, C = cfg.channels;
    std::vector<weight::TensorSpec> out;
    out.reserve(std::size_t{cfg.layers} * 16U + 3U);

    const std::string pre = tower_prefix();
    if (patch_embedding_2d) {
        out.push_back({pre + "embeddings.patch_embedding.weight", wire_dtype, {W, C * T * P * P}});
    } else {
        out.push_back({pre + "embeddings.patch_embedding.weight", wire_dtype, {W, C, T, P, P}});
    }
    if (cfg.patch_bias) {
        out.push_back({pre + "embeddings.patch_embedding.bias", wire_dtype, {W}});
    }
    if (cfg.embed_norm) {
        out.push_back({pre + "pre_layrnorm.weight", wire_dtype, {W}});
        out.push_back({pre + "pre_layrnorm.bias", wire_dtype, {W}});
    }
    for (std::uint32_t l = 0; l < cfg.layers; ++l) {
        const std::string lp = layer_prefix(l);
        out.push_back({lp + "layer_norm1.weight", wire_dtype, {W}});
        out.push_back({lp + "layer_norm1.bias", wire_dtype, {W}});
        out.push_back({lp + "layer_norm2.weight", wire_dtype, {W}});
        out.push_back({lp + "layer_norm2.bias", wire_dtype, {W}});
        for (const char* proj : {"q_proj", "k_proj", "v_proj", "out_proj"}) {
            out.push_back({lp + "self_attn." + proj + ".weight", wire_dtype, {W, W}});
            if (cfg.qkv_bias) out.push_back({lp + "self_attn." + proj + ".bias", wire_dtype, {W}});
        }
        out.push_back({lp + "mlp.fc1.weight", wire_dtype, {M, W}});
        out.push_back({lp + "mlp.fc2.weight", wire_dtype, {W, M}});
        if (cfg.mlp_bias) {
            out.push_back({lp + "mlp.fc1.bias", wire_dtype, {M}});
            out.push_back({lp + "mlp.fc2.bias", wire_dtype, {W}});
        }
    }
    return out;
}

std::vector<weight::TensorSpec> vision_tensor_specs(const VisionConfig& cfg, std::string_view wire_dtype,
                                                    bool patch_embedding_2d) {
    require(cfg.patch_merge_hidden > 0 && cfg.patch_merge_out > 0 && cfg.projector_mlp > 0,
            "projector widths must be non-zero to build the full vision tensor schema");
    auto out = vision_tower_tensor_specs(cfg, wire_dtype, patch_embedding_2d);
    const std::uint64_t merge_in = std::uint64_t{cfg.width} * cfg.merge * cfg.merge;
    const std::uint64_t mh = cfg.patch_merge_hidden;
    const std::uint64_t mo = cfg.patch_merge_out;
    const std::uint64_t pm = cfg.projector_mlp;
    const std::uint64_t proj = cfg.projection;

    out.push_back({"patch_merge_mlp.linear_1.weight", wire_dtype, {mh, merge_in}});
    out.push_back({"patch_merge_mlp.linear_1.bias", wire_dtype, {mh}});
    out.push_back({"patch_merge_mlp.linear_2.weight", wire_dtype, {mo, mh}});
    out.push_back({"patch_merge_mlp.linear_2.bias", wire_dtype, {mo}});
    out.push_back({"multi_modal_projector.linear_1.weight", wire_dtype, {pm, mo}});
    if (cfg.projector_bias) out.push_back({"multi_modal_projector.linear_1.bias", wire_dtype, {pm}});
    out.push_back({"multi_modal_projector.linear_2.weight", wire_dtype, {proj, pm}});
    if (cfg.projector_bias) out.push_back({"multi_modal_projector.linear_2.bias", wire_dtype, {proj}});
    return out;
}

VisionConfig open_vision_shard(const std::filesystem::path& shard_path, VisionConfig cfg,
                               weight::TensorLookup& lookup, std::string_view wire_dtype) {
    validate_config(cfg);
    std::shared_ptr<const weight::Source> source;
    if (const auto st = weight::open_source(shard_path.string(), source); !st)
        bad("cannot open vision shard " + shard_path.string() + ": " + st.detail);
    weight::TensorIndex index;
    if (const auto st = weight::index_safetensors(std::move(source), index); !st)
        bad("cannot index vision shard " + shard_path.string() + ": " + st.detail);

    const auto find_raw = [&](std::string_view name) -> const weight::RawTensor* {
        for (const auto& t : index.tensors)
            if (t.name == name) return &t;
        return nullptr;
    };
    const auto req_2d = [&](std::string_view name) -> const weight::RawTensor& {
        const auto* t = find_raw(name);
        require(t != nullptr, "missing tensor " + std::string(name));
        require(t->extents.size() == 2 && t->extents[0] > 0 && t->extents[1] > 0,
                "expected 2D tensor " + std::string(name));
        return *t;
    };

    const auto& pm1 = req_2d("patch_merge_mlp.linear_1.weight");
    const auto& pm2 = req_2d("patch_merge_mlp.linear_2.weight");
    const auto& mm1 = req_2d("multi_modal_projector.linear_1.weight");
    const auto& mm2 = req_2d("multi_modal_projector.linear_2.weight");

    const std::uint64_t expected_merge_in = std::uint64_t{cfg.width} * cfg.merge * cfg.merge;
    require(pm1.extents[1] == expected_merge_in, "patch_merge_mlp.linear_1 input width mismatch");
    require(pm2.extents[1] == pm1.extents[0], "patch_merge_mlp linear_2 input differs from linear_1 output");
    require(mm1.extents[1] == pm2.extents[0], "multi_modal_projector linear_1 input differs from patch_merge_mlp output");
    require(mm2.extents[1] == mm1.extents[0], "multi_modal_projector linear_2 input differs from linear_1 output");
    require(mm2.extents[0] == cfg.projection, "multi_modal_projector linear_2 output differs from projection_dim");

    if (cfg.patch_merge_hidden == 0) cfg.patch_merge_hidden = static_cast<std::uint32_t>(pm1.extents[0]);
    if (cfg.patch_merge_out == 0) cfg.patch_merge_out = static_cast<std::uint32_t>(pm2.extents[0]);
    if (cfg.projector_mlp == 0) cfg.projector_mlp = static_cast<std::uint32_t>(mm1.extents[0]);

    const auto* patch_raw = find_raw(tower_prefix() + "embeddings.patch_embedding.weight");
    require(patch_raw != nullptr, "missing patch_embedding.weight");
    const bool patch_2d = (patch_raw->extents.size() == 2);

    const auto specs = vision_tensor_specs(cfg, wire_dtype, patch_2d);
    const weight::TensorSchema schema{weight::Container::safetensors, "safetensors@1", specs, {}};
    if (const auto st = lookup.bind(std::move(index), schema); !st)
        bad("vision shard validation failed: " + st.detail);
    return cfg;
}

std::string VisionRecipe::id() const {
    return std::string("minimax-m3-vl-v1|filter=") + filter_name(resampler.filter) +
           "|aa=" + (resampler.antialias ? "1" : "0") +
           "|rope=half2d|merge_slot=" + (merge_slot_major ? "1" : "0") +
           "|pm_act=" + act_name(patch_merge_act) +
           "|wrap=" + (wrap_start_end ? "1" : "0");
}

VisionAdapter::VisionAdapter(VisionConfig config, std::string weights_digest, VisionRecipe recipe)
    : config_(std::move(config)), digest_(std::move(weights_digest)), recipe_(std::move(recipe)) {
    validate_config(config_);
    require(!digest_.empty(), "weights digest is required");
}

vision::EncoderConfig VisionAdapter::config() const {
    vision::EncoderConfig c;
    c.layers = config_.layers;
    c.width = config_.width;
    c.heads = config_.heads;
    c.mlp_width = config_.mlp_width;
    c.norm = vision::EncoderConfig::Norm::layernorm;
    c.eps = config_.eps;
    c.mlp = config_.mlp_act;
    c.qkv_bias = config_.qkv_bias;
    c.out_bias = config_.out_bias;
    c.mlp_bias = config_.mlp_bias;
    c.patch_bias = config_.patch_bias;
    c.qk_norm = false;
    c.pos = vision::EncoderConfig::Pos::rope2d;
    c.rope_theta = config_.rope_theta;
    c.rope_pairing = vision::EncoderConfig::RopePairing::half;
    c.patch = config_.patch;
    c.temporal = config_.temporal;
    c.channels = config_.channels;
    c.embed_norm = config_.embed_norm;
    c.final_norm = config_.final_norm;
    return c;
}

std::string VisionAdapter::identity() const { return "minimax-vision|" + digest_ + "|" + recipe_.id(); }

vision::ResizeRule VisionAdapter::resize() const {
    vision::ResizeRule r;
    r.multiple = config_.cell();
    r.min_pixels = config_.min_pixels;
    r.max_pixels = config_.max_pixels;
    r.max_rows = config_.max_image_tokens();
    r.max_aspect = config_.max_aspect;
    return r;
}

vision::Size VisionAdapter::target(int width, int height) const {
    require(width > 0 && height > 0, "empty image");
    if (config_.max_aspect > 0.0F) {
        const double hi = static_cast<double>(std::max(width, height));
        const double lo = static_cast<double>(std::min(width, height));
        require(hi / lo <= static_cast<double>(config_.max_aspect), "image aspect ratio exceeds max_aspect");
    }
    return vision::smart_resize(height, width, static_cast<int>(config_.cell()),
                                static_cast<double>(config_.min_pixels), static_cast<double>(config_.max_pixels));
}

std::uint64_t VisionAdapter::rows_for_size(int width, int height) const {
    const vision::Size t = target(width, height);
    const std::uint64_t cell = config_.cell();
    return (static_cast<std::uint64_t>(t.height) / cell) * (static_cast<std::uint64_t>(t.width) / cell);
}

vision::MergedGrid VisionAdapter::checked_grid(const vision::PatchGrid& grid) const {
    return vision::checked_merged_grid(grid, config_.merge, config_.max_image_tokens(), false);
}

vision::PatchGrid VisionAdapter::patches(const vision::Image& image) const {
    require(image.width > 0 && image.height > 0 && image.rgb.size() == image.pixels() * 3U, "empty image");
    const vision::Size t = target(image.width, image.height);
    vision::check_grid_axes(static_cast<std::uint64_t>(t.height) / config_.patch,
                            static_cast<std::uint64_t>(t.width) / config_.patch);

    vision::Image resized;
    const vision::Image* src = &image;
    if (t.width != image.width || t.height != image.height) {
        resized = vision::resize(image, t.width, t.height, recipe_.resampler);
        src = &resized;
    }

    const std::vector<float> pixels = vision::normalize_div255(*src, config_.mean, config_.stddev, false);
    const float* frame = pixels.data();
    vision::PatchSpec spec;
    spec.patch = static_cast<int>(config_.patch);
    spec.temporal = static_cast<int>(config_.temporal);
    spec.merge = static_cast<int>(config_.merge);
    vision::Patches p = vision::patchify(std::span<const float* const>(&frame, 1), src->height, src->width, spec);

    vision::PatchGrid g;
    g.grid_h = static_cast<unsigned>(p.grid_h);
    g.grid_w = static_cast<unsigned>(p.grid_w);
    g.rows = g.grid_h * g.grid_w;
    g.patch_dim = static_cast<unsigned>(p.feature);
    g.data = std::move(p.data);
    g.y.resize(g.rows);
    g.x.resize(g.rows);
    const unsigned m = config_.merge, mw = g.grid_w / m;
    for (unsigned r = 0; r < g.rows; ++r) {
        const unsigned block = r / (m * m), slot = r % (m * m);
        g.y[r] = static_cast<std::uint16_t>(block / mw * m + slot / m);
        g.x[r] = static_cast<std::uint16_t>(block % mw * m + slot % m);
    }
    (void)checked_grid(g);
    return g;
}

vision::PositionInputs VisionAdapter::positions(const vision::EncoderConfig& c, const vision::EncoderWeights& w,
                                                const vision::PatchGrid& g) const {
    // UNCONFIRMED 3D RoPE axis allocation: for single images t=0 so temporal rotation is identity;
    // default_positions applies standard 2D axial half-split (head_dim/4 h, head_dim/4 w).
    return vision::default_positions(c, w, g);
}

void VisionAdapter::bind(vision::WeightSource& s, vision::EncoderWeights& w) {
    w = {};
    const std::size_t W = config_.width, M = config_.mlp_width;
    const std::size_t patch_dim = config_.patch_dim();
    const auto own = [&w](std::size_t rows, std::size_t cols) {
        auto& v = w.owned.emplace_back(rows * cols, 0.0F);
        return vision::Tensor{v.data(), vision::Tensor::Type::f32, rows, cols};
    };
    const auto mut = [](const vision::Tensor& t) { return const_cast<float*>(static_cast<const float*>(t.data)); };

    const std::string pre = tower_prefix();
    w.patch_w = s.tensor(pre + "embeddings.patch_embedding.weight");
    expect_shape(w.patch_w, W, patch_dim, "patch_embedding.weight");
    if (config_.patch_bias) {
        w.patch_b = s.tensor(pre + "embeddings.patch_embedding.bias");
        expect_shape(w.patch_b, W, 1, "patch_embedding.bias");
    }
    if (config_.embed_norm) {
        w.embed_norm_w = s.tensor(pre + "pre_layrnorm.weight");
        w.embed_norm_b = s.tensor(pre + "pre_layrnorm.bias");
        expect_shape(w.embed_norm_w, W, 1, "pre_layrnorm.weight");
        expect_shape(w.embed_norm_b, W, 1, "pre_layrnorm.bias");
    }

    w.blocks.resize(config_.layers);
    for (std::uint32_t l = 0; l < config_.layers; ++l) {
        const std::string lp = layer_prefix(l);
        vision::BlockWeights& b = w.blocks[l];
        b.norm1_w = s.tensor(lp + "layer_norm1.weight");
        b.norm1_b = s.tensor(lp + "layer_norm1.bias");
        b.norm2_w = s.tensor(lp + "layer_norm2.weight");
        b.norm2_b = s.tensor(lp + "layer_norm2.bias");
        expect_shape(b.norm1_w, W, 1, "layer_norm1.weight");
        expect_shape(b.norm1_b, W, 1, "layer_norm1.bias");
        expect_shape(b.norm2_w, W, 1, "layer_norm2.weight");
        expect_shape(b.norm2_b, W, 1, "layer_norm2.bias");

        b.qkv_w = own(3U * W, W);
        if (config_.qkv_bias) b.qkv_b = own(3U * W, 1);
        std::size_t part = 0;
        for (const char* name : {"q_proj", "k_proj", "v_proj"}) {
            const vision::Tensor wt = s.tensor(lp + "self_attn." + name + ".weight");
            expect_shape(wt, W, W, name);
            copy_values(wt, mut(b.qkv_w) + part * W * W);
            if (config_.qkv_bias) {
                const vision::Tensor bt = s.tensor(lp + "self_attn." + name + ".bias");
                expect_shape(bt, W, 1, name);
                copy_values(bt, mut(b.qkv_b) + part * W);
            }
            ++part;
        }
        b.out_w = s.tensor(lp + "self_attn.out_proj.weight");
        expect_shape(b.out_w, W, W, "out_proj.weight");
        if (config_.out_bias) {
            b.out_b = s.tensor(lp + "self_attn.out_proj.bias");
            expect_shape(b.out_b, W, 1, "out_proj.bias");
        }
        b.mlp1_w = s.tensor(lp + "mlp.fc1.weight");
        b.mlp2_w = s.tensor(lp + "mlp.fc2.weight");
        expect_shape(b.mlp1_w, M, W, "mlp.fc1.weight");
        expect_shape(b.mlp2_w, W, M, "mlp.fc2.weight");
        if (config_.mlp_bias) {
            b.mlp1_b = s.tensor(lp + "mlp.fc1.bias");
            b.mlp2_b = s.tensor(lp + "mlp.fc2.bias");
            expect_shape(b.mlp1_b, M, 1, "mlp.fc1.bias");
            expect_shape(b.mlp2_b, W, 1, "mlp.fc2.bias");
        }
    }

    // Two chained 2-linear MLPs: patch_merge_mlp then multi_modal_projector.
    merge_w1_ = s.tensor("patch_merge_mlp.linear_1.weight");
    merge_b1_ = s.tensor("patch_merge_mlp.linear_1.bias");
    merge_w2_ = s.tensor("patch_merge_mlp.linear_2.weight");
    merge_b2_ = s.tensor("patch_merge_mlp.linear_2.bias");
    proj_w1_ = s.tensor("multi_modal_projector.linear_1.weight");
    proj_w2_ = s.tensor("multi_modal_projector.linear_2.weight");
    proj_b1_ = config_.projector_bias ? s.tensor("multi_modal_projector.linear_1.bias") : vision::Tensor{};
    proj_b2_ = config_.projector_bias ? s.tensor("multi_modal_projector.linear_2.bias") : vision::Tensor{};

    const std::size_t merge_in = W * std::size_t{config_.merge} * config_.merge;
    require(merge_w1_ && merge_w1_.cols == merge_in && merge_w1_.rows > 0, "patch_merge_mlp.linear_1.weight shape");
    expect_shape(merge_b1_, merge_w1_.rows, 1, "patch_merge_mlp.linear_1.bias");
    require(merge_w2_ && merge_w2_.cols == merge_w1_.rows && merge_w2_.rows > 0, "patch_merge_mlp.linear_2.weight shape");
    expect_shape(merge_b2_, merge_w2_.rows, 1, "patch_merge_mlp.linear_2.bias");
    require(proj_w1_ && proj_w1_.cols == merge_w2_.rows && proj_w1_.rows > 0, "multi_modal_projector.linear_1.weight shape");
    if (proj_b1_) expect_shape(proj_b1_, proj_w1_.rows, 1, "multi_modal_projector.linear_1.bias");
    expect_shape(proj_w2_, config_.projection, proj_w1_.rows, "multi_modal_projector.linear_2.weight");
    if (proj_b2_) expect_shape(proj_b2_, config_.projection, 1, "multi_modal_projector.linear_2.bias");

    config_.patch_merge_hidden = static_cast<std::uint32_t>(merge_w1_.rows);
    config_.patch_merge_out = static_cast<std::uint32_t>(merge_w2_.rows);
    config_.projector_mlp = static_cast<std::uint32_t>(proj_w1_.rows);
}

std::vector<std::pair<vision::Tensor, vision::Tensor>> VisionAdapter::projector_linears() const {
    if (!merge_w1_) return {};
    return {{merge_w1_, merge_b1_}, {merge_w2_, merge_b2_}, {proj_w1_, proj_b1_}, {proj_w2_, proj_b2_}};
}

vision::EncoderOptions VisionAdapter::device_options() const {
    vision::EncoderOptions o;
    o.host_projector = true;  // chained 2-linear MLPs run via DenseOps::linear(), never merge_project()
    return o;
}

unsigned VisionAdapter::max_encoder_rows() const {
    return config_.max_image_tokens() * config_.merge * config_.merge;
}

std::vector<float> VisionAdapter::project_f32(const vision::EncoderOutput& hidden, const vision::PatchGrid& grid,
                                              vision::DenseOps& dense) const {
    require(static_cast<bool>(merge_w1_) && static_cast<bool>(proj_w2_), "bind() must run before project()");
    const vision::MergedGrid mg = checked_grid(grid);
    const std::size_t W = config_.width;
    const std::size_t cell = std::size_t{config_.merge} * config_.merge;
    require(hidden.width == W && hidden.rows == grid.rows && hidden.hidden.size() == std::size_t{grid.rows} * W,
            "unexpected encoder output shape");

    const std::size_t tokens = mg.tokens;
    const std::size_t merge_in = cell * W;
    std::vector<float> merged(tokens * merge_in);
    for (std::size_t t = 0; t < tokens; ++t) {
        for (std::size_t s = 0; s < cell; ++s) {
            const float* src = hidden.hidden.data() + (t * cell + s) * W;
            float* dst = merged.data() + t * merge_in;
            if (recipe_.merge_slot_major) {
                std::copy_n(src, W, dst + s * W);
            } else {
                for (std::size_t c = 0; c < W; ++c) dst[c * cell + s] = src[c];
            }
        }
    }

    std::vector<float> h1(tokens * merge_w1_.rows);
    dense.linear(merge_w1_, merge_b1_, merged.data(), tokens, h1.data());
    for (float& v : h1) v = vision::activate(recipe_.patch_merge_act, v);

    std::vector<float> h2(tokens * merge_w2_.rows);
    dense.linear(merge_w2_, merge_b2_, h1.data(), tokens, h2.data());

    std::vector<float> p1(tokens * proj_w1_.rows);
    dense.linear(proj_w1_, proj_b1_, h2.data(), tokens, p1.data());
    for (float& v : p1) v = vision::activate(config_.projector_act, v);

    std::vector<float> out(tokens * config_.projection);
    dense.linear(proj_w2_, proj_b2_, p1.data(), tokens, out.data());
    return out;
}

void VisionAdapter::project(vision::EncoderOutput& hidden, const vision::PatchGrid& grid, vision::DenseOps& dense,
                            vision::ProjectedRows& out) {
    const std::vector<float> rows = project_f32(hidden, grid, dense);
    const vision::MergedGrid mg = checked_grid(grid);
    out = {};
    out.rows = mg.tokens;
    out.width = config_.projection;
    out.bf16 = vision::to_bf16_rows(rows.data(), rows.size());
}

vision::SpanLayout VisionAdapter::layout(const vision::PatchGrid& grid) const {
    const vision::MergedGrid mg = checked_grid(grid);
    vision::SpanLayout span;
    span.grid_h = mg.grid_h;
    span.grid_w = mg.grid_w;
    span.real_token_id = config_.image_token_id;
    span.role.reserve(mg.tokens + (recipe_.wrap_start_end ? 2U : 0U));
    span.lm_pos.reserve(span.role.capacity());
    if (recipe_.wrap_start_end) {
        span.role.push_back(vision::SpanLayout::Role::start);
        span.lm_pos.push_back({0U, 0U, 0U});
    }
    for (std::uint32_t i = 0; i < mg.tokens; ++i) {
        span.role.push_back(vision::SpanLayout::Role::image);
        span.lm_pos.push_back({i + (recipe_.wrap_start_end ? 1U : 0U), 0U, 0U});
    }
    if (recipe_.wrap_start_end) {
        span.role.push_back(vision::SpanLayout::Role::end);
        span.lm_pos.push_back({mg.tokens + 1U, 0U, 0U});
    }
    return span;
}

}  // namespace strix::minimax
