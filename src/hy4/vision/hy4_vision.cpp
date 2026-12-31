#include "hy4/vision/hy4_vision.hpp"

#include "strix/serve/json.hpp"
#include "strix/vision/host_math.hpp"
#include "vision/encoder_layout.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace strix::hy4 {
namespace {

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument("hy4 vision: " + what); }

void require(bool ok, const std::string& what) {
    if (!ok) bad(what);
}

std::string bits(float v) {
    require(std::isfinite(v), "non-finite float parameter in identity");
    std::ostringstream s;
    s << std::hex << std::setfill('0') << std::setw(8) << std::bit_cast<std::uint32_t>(v);
    return s.str();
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

std::uint32_t read_u32(const serve::Json& obj, const char* key, std::uint32_t fallback, bool required = false) {
    const auto* v = obj.find(key);
    if (!v) {
        if (required) bad(std::string("missing required config key ") + key);
        return fallback;
    }
    require(v->is_number(), std::string("config key ") + key + " must be a number");
    const double d = v->as_double();
    require(std::isfinite(d) && d >= 0.0 && d <= static_cast<double>(std::numeric_limits<std::uint32_t>::max()) &&
                std::floor(d) == d,
            std::string("config key ") + key + " must be an unsigned integer");
    return static_cast<std::uint32_t>(d);
}

float read_f32(const serve::Json& obj, const char* key, float fallback) {
    const auto* v = obj.find(key);
    if (!v) return fallback;
    require(v->is_number(), std::string("config key ") + key + " must be a number");
    const float f = static_cast<float>(v->as_double());
    require(std::isfinite(f), std::string("config key ") + key + " must be finite");
    return f;
}

bool read_bool(const serve::Json& obj, const char* key, bool fallback) {
    const auto* v = obj.find(key);
    if (!v) return fallback;
    require(v->is_bool(), std::string("config key ") + key + " must be a boolean");
    return v->as_bool();
}

std::string read_str(const serve::Json& obj, const char* key, const std::string& fallback = {}) {
    const auto* v = obj.find(key);
    if (!v) return fallback;
    require(v->is_string(), std::string("config key ") + key + " must be a string");
    return v->as_string();
}

std::uint32_t try_isqrt_exact(std::size_t n) noexcept {
    if (n == 0) return 0U;
    const auto r = static_cast<std::uint64_t>(std::llround(std::sqrt(static_cast<double>(n))));
    if (r == 0 || r * r != static_cast<std::uint64_t>(n) || r > std::numeric_limits<std::uint32_t>::max()) return 0U;
    return static_cast<std::uint32_t>(r);
}

vision::Tensor owned(vision::EncoderWeights& w, std::vector<float> data, std::size_t rows, std::size_t cols) {
    require(data.size() == rows * cols, "internal owned tensor size mismatch");
    auto& stored = w.owned.emplace_back(std::move(data));
    return vision::Tensor{stored.data(), vision::Tensor::Type::f32, rows, cols};
}

vision::Tensor need(vision::WeightSource& source, const std::string& name, std::size_t rows, std::size_t cols) {
    require(source.has(name), "missing tensor " + name);
    auto t = source.tensor(name);
    require(t.rows * t.cols == rows * cols, "unexpected shape for tensor " + name);
    t.rows = rows;
    t.cols = cols;
    return t;
}

vision::Tensor need_any(vision::WeightSource& source, const std::string& name) {
    require(source.has(name), "missing tensor " + name);
    auto t = source.tensor(name);
    require(static_cast<bool>(t) && t.size() > 0, "empty tensor " + name);
    return t;
}

vision::Tensor concat_rows(vision::EncoderWeights& w, const vision::Tensor& q, const vision::Tensor& k,
                           const vision::Tensor& v, std::size_t width, std::size_t cols) {
    std::vector<float> fused(3U * width * cols);
    const std::size_t chunk = width * cols;
    for (std::size_t i = 0; i < chunk; ++i) {
        fused[i] = q.at(i);
        fused[chunk + i] = k.at(i);
        fused[2U * chunk + i] = v.at(i);
    }
    return owned(w, std::move(fused), 3U * width, cols);
}

std::vector<float> to_f32_vec(const vision::Tensor& t) {
    std::vector<float> out(t.size());
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = t.at(i);
    return out;
}

}  // namespace

VisionConfig parse_vision_config(const std::string& config_json_text) {
    const auto root = serve::parse_json_unique(config_json_text, 1U << 20U, 65536U);
    require(root.is_object(), "config.json root must be an object");

    const std::string top_type = read_str(root, "model_type");
    require(top_type == "hy_v4_flash", "model_type must be hy_v4_flash, got '" + top_type + "'");

    const auto* vc = root.find("vision_config");
    require(vc && vc->is_object(), "config.json has no vision_config object");
    const std::string vc_type = read_str(*vc, "model_type");
    require(vc_type == "hy_v4_flash", "vision_config.model_type must be hy_v4_flash");

    VisionConfig c;
    c.image_start_token_id = read_u32(root, "image_start_token_id", kImageStartToken);
    c.image_end_token_id = read_u32(root, "image_end_token_id", kImageEndToken);
    c.image_token_id = read_u32(root, "image_token_id", kImageToken);
    c.image_newline_token_id = read_u32(root, "image_newline_token_id", kImageNewlineToken);

    c.layers = read_u32(*vc, "num_hidden_layers", c.layers, true);
    c.width = read_u32(*vc, "hidden_size", c.width, true);
    c.heads = read_u32(*vc, "num_attention_heads", c.heads, true);
    c.kv_heads = read_u32(*vc, "num_key_value_heads", c.heads);
    c.mlp_width = read_u32(*vc, "intermediate_size", c.mlp_width, true);
    c.out_hidden = read_u32(*vc, "out_hidden_size", c.out_hidden, true);
    c.text_hidden = read_u32(*vc, "text_hidden_size", c.out_hidden);
    c.patch = read_u32(*vc, "patch_size", c.patch, true);
    c.merge = read_u32(*vc, "spatial_merge_size", read_u32(root, "spatial_merge_size", c.merge));
    c.temporal = read_u32(*vc, "temporal_patch_size", c.temporal);
    c.channels = read_u32(*vc, "num_channels", c.channels);
    c.min_image_size = read_u32(*vc, "min_image_size", c.min_image_size);
    c.max_image_size = read_u32(*vc, "max_image_size", c.max_image_size);
    c.max_image_tokens = read_u32(*vc, "img_max_token_num", c.max_image_tokens);
    c.max_vit_seq_len = read_u32(*vc, "max_vit_seq_len", c.max_vit_seq_len);
    c.patch_bias = read_bool(*vc, "add_patchemb_bias", c.patch_bias);
    c.remove_prenorm = read_bool(*vc, "remove_prenorm", c.remove_prenorm);
    c.perceive_pre_norm = read_bool(*vc, "perceive_pre_norm", c.perceive_pre_norm);
    c.perceive_post_norm = read_bool(*vc, "perceive_post_norm", c.perceive_post_norm);
    c.rms_norm_eps = read_f32(*vc, "rms_norm_eps", c.rms_norm_eps);
    c.rope_theta = read_f32(*vc, "rope_2d_theta", c.rope_theta);
    c.rope_2d_percent = read_f32(*vc, "rope_2d_percent", c.rope_2d_percent);

    const std::string act = read_str(*vc, "hidden_act", "gelu");
    require(act == "gelu", "unsupported vision_config.hidden_act '" + act + "' (expected gelu)");
    const std::string proj = read_str(*vc, "projector_type", "rmsnorm_mlp_adapter");
    require(proj == "rmsnorm_mlp_adapter", "unsupported vision_config.projector_type '" + proj + "'");
    const std::string interp = read_str(*vc, "interpolate_mode", "bilinear");
    require(interp == "bilinear", "unsupported vision_config.interpolate_mode '" + interp + "'");
    require(c.temporal == 1U, "only temporal_patch_size == 1 is supported for images");
    require(c.channels == 3U, "vision_config.num_channels must be 3");
    require(c.heads > 0U && c.kv_heads == c.heads, "vision tower requires MHA (num_key_value_heads == num_attention_heads)");
    require(c.width > 0U && c.width % c.heads == 0U, "vision_config.hidden_size must be divisible by num_attention_heads");
    require(c.patch > 0U && c.merge > 0U, "patch_size and spatial_merge_size must be positive");
    require(c.min_image_size >= c.cell() && c.max_image_size >= c.min_image_size,
            "invalid min_image_size / max_image_size");
    require(c.max_image_tokens > 0U && c.max_image_tokens <= 16384U, "img_max_token_num out of range");
    require(c.rms_norm_eps > 0.0F && c.rms_norm_eps < 1e-2F, "rms_norm_eps out of range");
    require(c.rope_theta > 1.0F, "rope_2d_theta must be > 1");
    require(c.rope_2d_percent == 1.0F, "only full 2D RoPE (rope_2d_percent == 1.0) is supported");
    require(c.out_hidden == c.text_hidden, "out_hidden_size must match text_hidden_size");
    require(c.remove_prenorm, "remove_prenorm == false is not supported for Hy4-flash");
    require(c.perceive_pre_norm && !c.perceive_post_norm,
            "expected perceive_pre_norm == true and perceive_post_norm == false");

    c.default_pos_grid = std::max(1U, c.max_image_size / c.patch);

    if (const auto* tc = root.find("text_config"); tc && tc->is_object()) {
        c.text_hidden = read_u32(*tc, "hidden_size", c.text_hidden);
        c.vocab_size = read_u32(*tc, "vocab_size", c.vocab_size);
        require(c.out_hidden == c.text_hidden, "vision out_hidden_size must match text_config.hidden_size");
        if (const auto* rp = tc->find("rope_parameters"); rp && rp->is_object()) {
            const auto* sa = rp->find("sliding_attention");
            if (!sa || !sa->is_object()) sa = rp->find("deepseek_sparse_attention");
            if (sa && sa->is_object()) {
                c.mrope_interleaved = read_bool(*sa, "mrope_interleaved", c.mrope_interleaved);
                if (const auto* sec = sa->find("mrope_section"); sec && sec->is_array()) {
                    require(sec->as_array().size() == 3U, "mrope_section must have 3 entries");
                    std::uint32_t sum = 0;
                    for (std::size_t i = 0; i < 3U; ++i) {
                        const auto& item = sec->as_array()[i];
                        require(item.is_number() && item.as_double() >= 0.0 && std::floor(item.as_double()) == item.as_double(),
                                "mrope_section entries must be non-negative integers");
                        c.mrope_section[i] = static_cast<std::uint32_t>(item.as_double());
                        sum += c.mrope_section[i];
                    }
                    const std::uint32_t rope_half = read_u32(*tc, "qk_rope_head_dim", 64U) / 2U;
                    require(sum == rope_half, "mrope_section sum must equal qk_rope_head_dim / 2");
                }
            }
        }
    }

    require(c.image_start_token_id < c.vocab_size && c.image_end_token_id < c.vocab_size &&
                c.image_token_id < c.vocab_size && c.image_newline_token_id < c.vocab_size,
            "image special token ids exceed vocab_size");
    return c;
}

std::vector<weight::TensorSpec> vision_tensor_specs(const VisionConfig& c, std::uint64_t pos_grid,
                                                    std::uint64_t proj_hidden, bool norm_pre_merge,
                                                    bool pos_has_cls, bool conv_projector) {
    const std::uint64_t W = c.width;
    const std::uint64_t M = c.mlp_width;
    const std::uint64_t P = c.patch;
    const std::uint64_t C = c.channels;
    const std::uint64_t MD = c.merged_width();
    const std::uint64_t O = c.out_hidden;
    std::vector<weight::TensorSpec> specs;
    const auto add = [&](std::string name, std::vector<std::uint64_t> extents) {
        specs.push_back({std::move(name), "BF16", std::move(extents), true, {}});
    };
    add("vit.embeddings.patch_embedding.weight", {W, C, P, P});
    if (c.patch_bias) add("vit.embeddings.patch_embedding.bias", {W});
    add("vit.embeddings.position_embedding.weight", {pos_grid * pos_grid + (pos_has_cls ? 1U : 0U), W});
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const std::string p = "vit.layers." + std::to_string(l) + ".";
        add(p + "input_layernorm.weight", {W});
        add(p + "input_layernorm.bias", {W});
        add(p + "post_attention_layernorm.weight", {W});
        add(p + "post_attention_layernorm.bias", {W});
        for (const char* proj : {"q_proj", "k_proj", "v_proj", "o_proj"}) {
            add(p + "self_attn." + proj + ".weight", {W, W});
            add(p + "self_attn." + proj + ".bias", {W});
        }
        add(p + "mlp.dense_h_to_4h.weight", {M, W});
        add(p + "mlp.dense_h_to_4h.bias", {M});
        add(p + "mlp.dense_4h_to_h.weight", {W, M});
        add(p + "mlp.dense_4h_to_h.bias", {W});
    }
    add("vit.perceive.norm.weight", {norm_pre_merge ? W : MD});
    if (conv_projector) {
        add("vit.perceive.proj.0.weight", {proj_hidden, W, c.merge, c.merge});
        add("vit.perceive.proj.0.bias", {proj_hidden});
        add("vit.perceive.proj.2.weight", {O, proj_hidden, 1U, 1U});
        add("vit.perceive.proj.2.bias", {O});
    } else {
        add("vit.perceive.proj.0.weight", {proj_hidden, MD});
        add("vit.perceive.proj.0.bias", {proj_hidden});
        add("vit.perceive.proj.2.weight", {O, proj_hidden});
        add("vit.perceive.proj.2.bias", {O});
    }
    add("vit.perceive.image_newline", {O});
    return specs;
}

std::string VisionRecipe::id() const {
    std::ostringstream s;
    s << "mean=" << bits(mean[0]) << "," << bits(mean[1]) << "," << bits(mean[2])
      << "|std=" << bits(stddev[0]) << "," << bits(stddev[1]) << "," << bits(stddev[2])
      << "|resample=" << filter_name(resampler.filter) << (resampler.antialias ? "-aa" : "-noaa")
      << "|lneps=" << bits(block_ln_eps)
      << "|merge=" << (merge_slot_major ? "slot" : "ch")
      << "|nl=" << (row_newlines ? "1" : "0")
      << "|pact=" << act_name(projector_act);
    return s.str();
}

VisionAdapter::VisionAdapter(VisionConfig config, std::string weights_digest, VisionRecipe recipe)
    : config_(std::move(config)), digest_(std::move(weights_digest)), recipe_(std::move(recipe)),
      pos_grid_(config_.default_pos_grid) {
    require(!digest_.empty(), "weights digest is required");
    require(recipe_.block_ln_eps > 0.0F && std::isfinite(recipe_.block_ln_eps), "invalid block_ln_eps");
    for (std::size_t i = 0; i < 3U; ++i)
        require(std::isfinite(recipe_.mean[i]) && std::isfinite(recipe_.stddev[i]) && recipe_.stddev[i] > 0.0F,
                "invalid image mean / stddev");
    vision::validate(this->config());
}

vision::EncoderConfig VisionAdapter::config() const {
    vision::EncoderConfig c;
    c.layers = config_.layers;
    c.width = config_.width;
    c.heads = config_.heads;
    c.mlp_width = config_.mlp_width;
    c.norm = vision::EncoderConfig::Norm::layernorm;
    c.eps = recipe_.block_ln_eps;
    c.mlp = vision::EncoderConfig::Mlp::gelu;
    c.qkv_bias = true;
    c.out_bias = true;
    c.mlp_bias = true;
    c.patch_bias = config_.patch_bias;
    c.qk_norm = false;
    c.pos = vision::EncoderConfig::Pos::rope2d_plus_learned;
    c.rope_theta = config_.rope_theta;
    c.rope_pairing = vision::EncoderConfig::RopePairing::half;
    c.pos_grid = pos_grid_ ? pos_grid_ : config_.default_pos_grid;
    c.patch = config_.patch;
    c.temporal = config_.temporal;
    c.channels = config_.channels;
    c.embed_norm = false;
    c.final_norm = false;  // RMSNorm vit.perceive.norm.weight runs in project_f32()
    return c;
}

std::string VisionAdapter::identity() const {
    std::ostringstream s;
    s << "hy4-flash-vision-v1|" << digest_ << "|" << recipe_.id()
      << "|p=" << config_.patch << "|m=" << config_.merge
      << "|min=" << config_.min_image_size << "|max=" << config_.max_image_size
      << "|maxtok=" << config_.max_image_tokens
      << "|rmsp=" << bits(config_.rms_norm_eps)
      << "|theta=" << bits(config_.rope_theta)
      << "|pgrid=" << pos_grid_
      << "|npre=" << (norm_pre_merge_ ? "1" : "0");
    if (pos_has_cls_) s << "|pcls=1";
    return s.str();
}

vision::ResizeRule VisionAdapter::resize() const {
    vision::ResizeRule r;
    r.multiple = config_.cell();
    r.min_pixels = config_.min_pixels();
    r.max_pixels = config_.max_pixels();
    r.max_rows = config_.max_span_rows();
    return r;
}

vision::Size VisionAdapter::target(int width, int height) const {
    require(width > 0 && height > 0, "image dimensions must be positive");
    const auto cell = static_cast<int>(config_.cell());
    vision::Size out = vision::smart_resize(height, width, cell, static_cast<double>(config_.min_pixels()),
                                            static_cast<double>(config_.max_pixels()));
    require(out.width > 0 && out.height > 0, "resized dimensions must be positive");
    require(out.width % cell == 0 && out.height % cell == 0, "resized dimensions must be multiples of patch * merge");
    const auto mh = static_cast<std::uint64_t>(out.height / cell);
    const auto mw = static_cast<std::uint64_t>(out.width / cell);
    require(mh * mw <= config_.max_image_tokens, "resized image exceeds img_max_token_num");
    const std::uint64_t span_rows = mh * mw + (recipe_.row_newlines ? mh : 0U);
    require(span_rows <= config_.max_span_rows(), "resized image exceeds maximum span rows");
    vision::check_grid_axes(static_cast<std::uint64_t>(out.height) / config_.patch,
                            static_cast<std::uint64_t>(out.width) / config_.patch);
    return out;
}

std::size_t VisionAdapter::span_row_count(const vision::MergedGrid& mg) const noexcept {
    return std::size_t{mg.tokens} + (recipe_.row_newlines ? std::size_t{mg.grid_h} : 0U);
}

std::uint64_t VisionAdapter::rows_for_size(int width, int height) const {
    const vision::Size sz = target(width, height);
    const auto cell = static_cast<int>(config_.cell());
    const std::uint64_t mh = static_cast<std::uint64_t>(sz.height / cell);
    const std::uint64_t mw = static_cast<std::uint64_t>(sz.width / cell);
    return mh * mw + (recipe_.row_newlines ? mh : 0U);
}

vision::PatchGrid VisionAdapter::patches(const vision::Image& image) const {
    require(image.width > 0 && image.height > 0 && image.rgb.size() == image.pixels() * 3U, "invalid image buffer");
    const vision::Size sz = target(image.width, image.height);
    const vision::Image resized = (sz.width == image.width && sz.height == image.height)
                                      ? image
                                      : vision::resize(image, sz.width, sz.height, recipe_.resampler);
    const std::vector<float> norm = vision::normalize_div255(resized, recipe_.mean, recipe_.stddev, false);
    const float* frame = norm.data();
    vision::PatchSpec ps;
    ps.patch = static_cast<int>(config_.patch);
    ps.temporal = static_cast<int>(config_.temporal);
    ps.merge = static_cast<int>(config_.merge);
    vision::Patches p = vision::patchify(std::span<const float* const>(&frame, 1), sz.height, sz.width, ps);
    vision::check_grid_axes(static_cast<std::uint64_t>(p.grid_h), static_cast<std::uint64_t>(p.grid_w));

    vision::PatchGrid g;
    g.grid_h = static_cast<unsigned>(p.grid_h);
    g.grid_w = static_cast<unsigned>(p.grid_w);
    g.rows = static_cast<unsigned>(p.rows());
    g.patch_dim = static_cast<unsigned>(p.feature);
    g.data = std::move(p.data);
    g.y.resize(g.rows);
    g.x.resize(g.rows);
    // Emit coordinates matching vision::patchify's merge x merge block row order.
    const unsigned m = config_.merge;
    const unsigned mg_h = g.grid_h / m;
    const unsigned mg_w = g.grid_w / m;
    unsigned r = 0;
    for (unsigned my = 0; my < mg_h; ++my)
        for (unsigned mx = 0; mx < mg_w; ++mx)
            for (unsigned dy = 0; dy < m; ++dy)
                for (unsigned dx = 0; dx < m; ++dx) {
                    g.y[r] = static_cast<std::uint16_t>(my * m + dy);
                    g.x[r] = static_cast<std::uint16_t>(mx * m + dx);
                    ++r;
                }
    return g;
}

void VisionAdapter::bind(vision::WeightSource& source, vision::EncoderWeights& weights) {
    const std::size_t W = config_.width;
    const std::size_t M = config_.mlp_width;
    const std::size_t MD = config_.merged_width();
    const std::size_t O = config_.out_hidden;
    const std::size_t PD = std::size_t{config_.channels} * config_.temporal * config_.patch * config_.patch;

    weights = {};
    weights.patch_w = need(source, "vit.embeddings.patch_embedding.weight", W, PD);
    if (config_.patch_bias) weights.patch_b = need(source, "vit.embeddings.patch_embedding.bias", W, 1);

    const auto pos = need_any(source, "vit.embeddings.position_embedding.weight");
    require(pos.size() % W == 0, "vit.embeddings.position_embedding.weight size is not divisible by hidden_size");
    const std::size_t pos_rows = pos.size() / W;
    if (const std::uint32_t g = try_isqrt_exact(pos_rows); g != 0U) {
        pos_grid_ = g;
        pos_has_cls_ = false;
        weights.pos_embed = vision::Tensor{pos.data, pos.type, pos_rows, W};
    } else if (pos_rows > 1U) {
        const std::uint32_t g_cls = try_isqrt_exact(pos_rows - 1U);
        require(g_cls != 0U, "vit.embeddings.position_embedding.weight rows must form a square grid (or 1 + square grid)");
        require(pos.data != nullptr, "vit.embeddings.position_embedding.weight has null host buffer");
        pos_grid_ = g_cls;
        pos_has_cls_ = true;
        // Official Hy4/Hy4.1 checkpoints store a leading CLS/extra row at index 0 followed by the G x G spatial grid.
        const std::size_t elem_bytes = (pos.type == vision::Tensor::Type::f32) ? 4U : 2U;
        const auto* spatial_ptr = static_cast<const std::byte*>(pos.data) + W * elem_bytes;
        weights.pos_embed = vision::Tensor{spatial_ptr, pos.type, pos_rows - 1U, W};
    } else {
        bad("vit.embeddings.position_embedding.weight rows is not a square grid");
    }

    weights.blocks.resize(config_.layers);
    for (std::uint32_t l = 0; l < config_.layers; ++l) {
        const std::string p = "vit.layers." + std::to_string(l) + ".";
        auto& b = weights.blocks[l];
        b.norm1_w = need(source, p + "input_layernorm.weight", W, 1);
        b.norm1_b = need(source, p + "input_layernorm.bias", W, 1);
        b.norm2_w = need(source, p + "post_attention_layernorm.weight", W, 1);
        b.norm2_b = need(source, p + "post_attention_layernorm.bias", W, 1);

        const auto qw = need(source, p + "self_attn.q_proj.weight", W, W);
        const auto kw = need(source, p + "self_attn.k_proj.weight", W, W);
        const auto vw = need(source, p + "self_attn.v_proj.weight", W, W);
        b.qkv_w = concat_rows(weights, qw, kw, vw, W, W);

        const auto qb = need(source, p + "self_attn.q_proj.bias", W, 1);
        const auto kb = need(source, p + "self_attn.k_proj.bias", W, 1);
        const auto vb = need(source, p + "self_attn.v_proj.bias", W, 1);
        b.qkv_b = concat_rows(weights, qb, kb, vb, W, 1);

        b.out_w = need(source, p + "self_attn.o_proj.weight", W, W);
        b.out_b = need(source, p + "self_attn.o_proj.bias", W, 1);
        b.mlp1_w = need(source, p + "mlp.dense_h_to_4h.weight", M, W);
        b.mlp1_b = need(source, p + "mlp.dense_h_to_4h.bias", M, 1);
        b.mlp2_w = need(source, p + "mlp.dense_4h_to_h.weight", W, M);
        b.mlp2_b = need(source, p + "mlp.dense_4h_to_h.bias", W, 1);
    }

    perceive_norm_w_ = need_any(source, "vit.perceive.norm.weight");
    if (perceive_norm_w_.size() == MD) {
        norm_pre_merge_ = false;
    } else if (perceive_norm_w_.size() == W) {
        norm_pre_merge_ = true;
    } else {
        bad("vit.perceive.norm.weight length must equal width or merged_width");
    }
    perceive_norm_f32_ = to_f32_vec(perceive_norm_w_);

    const auto p0w = need_any(source, "vit.perceive.proj.0.weight");
    require(p0w.rows > 0 && p0w.rows <= 65536 && p0w.cols == MD,
            "vit.perceive.proj.0.weight must be [proj_hidden, merged_width]");
    proj_hidden_ = static_cast<std::uint32_t>(p0w.rows);
    proj0_w_ = p0w;
    proj0_b_ = need(source, "vit.perceive.proj.0.bias", proj_hidden_, 1);
    proj2_w_ = need(source, "vit.perceive.proj.2.weight", O, proj_hidden_);
    proj2_b_ = need(source, "vit.perceive.proj.2.bias", O, 1);

    if (recipe_.row_newlines || source.has("vit.perceive.image_newline")) {
        image_newline_ = need(source, "vit.perceive.image_newline", O, 1);
        image_newline_f32_ = to_f32_vec(image_newline_);
    } else {
        image_newline_ = {};
        image_newline_f32_.clear();
    }
    bound_ = true;
}

vision::MergedGrid VisionAdapter::checked_grid(const vision::PatchGrid& grid) const {
    const vision::MergedGrid mg = vision::checked_merged_grid(grid, config_.merge, config_.max_image_tokens, false);
    require(span_row_count(mg) <= config_.max_span_rows(), "patch grid exceeds maximum span rows");
    return mg;
}

std::vector<float> VisionAdapter::project_f32(const vision::EncoderOutput& hidden, const vision::PatchGrid& grid,
                                              vision::DenseOps& dense) const {
    require(bound_, "bind() must be called before project()");
    const vision::MergedGrid mg = checked_grid(grid);
    const std::size_t W = config_.width;
    const std::size_t m = config_.merge;
    const std::size_t cell = m * m;
    const std::size_t MD = cell * W;
    const std::size_t O = config_.out_hidden;
    require(hidden.width == W && hidden.rows == grid.rows && hidden.hidden.size() == std::size_t{grid.rows} * W,
            "hidden state shape disagrees with patch grid");

    // Keep each FP64 reduction on one worker, including when normalizing in place.
    const auto rms_norm = [&](const float* x, std::size_t rows, std::size_t width, float* y) {
        vision::layout::parallel_ranges(rows, width * 4U, [&](std::size_t first, std::size_t last) {
            vision::norm_rows(x + first * width, last - first, width, perceive_norm_f32_.data(), nullptr,
                              config_.rms_norm_eps, false, y + first * width);
        });
    };

    const float* src = hidden.hidden.data();
    std::vector<float> normed_patches;
    if (norm_pre_merge_) {
        normed_patches.resize(hidden.hidden.size());
        rms_norm(src, grid.rows, W, normed_patches.data());
        src = normed_patches.data();
    }

    // Build [mg.tokens][MD] merged cell input in patchify block order (mg.tokens cells, each cell has `cell` consecutive rows).
    std::vector<float> merged(std::size_t{mg.tokens} * MD);
    vision::layout::parallel_ranges(mg.tokens, MD, [&](std::size_t first, std::size_t last) {
        for (std::size_t t = first; t < last; ++t) {
            float* dst = merged.data() + t * MD;
            for (std::size_t s = 0; s < cell; ++s) {
                const float* row = src + (t * cell + s) * W;
                if (recipe_.merge_slot_major) {
                    std::copy_n(row, W, dst + s * W);
                } else {
                    for (std::size_t c = 0; c < W; ++c) dst[c * cell + s] = row[c];
                }
            }
        }
    });

    if (!norm_pre_merge_) rms_norm(merged.data(), mg.tokens, MD, merged.data());

    std::vector<float> mid(std::size_t{mg.tokens} * proj_hidden_);
    dense.linear(proj0_w_, proj0_b_, merged.data(), mg.tokens, mid.data());
    vision::layout::parallel_ranges(mid.size(), 16U, [&](std::size_t first, std::size_t last) {
        for (std::size_t i = first; i < last; ++i) mid[i] = vision::activate(recipe_.projector_act, mid[i]);
    });

    std::vector<float> projected(std::size_t{mg.tokens} * O);
    dense.linear(proj2_w_, proj2_b_, mid.data(), mg.tokens, projected.data());

    if (!recipe_.row_newlines) return projected;

    std::vector<float> out(span_row_count(mg) * O);
    const std::size_t row_size = std::size_t{mg.grid_w} * O;
    vision::layout::parallel_ranges(mg.grid_h, row_size + O, [&](std::size_t first, std::size_t last) {
        for (std::size_t r = first; r < last; ++r) {
            float* dst = out.data() + r * (row_size + O);
            std::copy_n(projected.data() + r * row_size, row_size, dst);
            std::copy_n(image_newline_f32_.data(), O, dst + row_size);
        }
    });
    return out;
}

void VisionAdapter::project(vision::EncoderOutput& hidden, const vision::PatchGrid& grid, vision::DenseOps& dense,
                            vision::ProjectedRows& out) {
    const vision::MergedGrid mg = checked_grid(grid);
    const std::vector<float> f32 = project_f32(hidden, grid, dense);
    out = {};
    out.rows = static_cast<unsigned>(span_row_count(mg));
    out.width = config_.out_hidden;
    out.bf16.resize(f32.size());
    vision::layout::parallel_ranges(f32.size(), 1U, [&](std::size_t first, std::size_t last) {
        for (std::size_t i = first; i < last; ++i) out.bf16[i] = vision::to_bf16(f32[i]);
    });
}

vision::SpanLayout VisionAdapter::layout(const vision::PatchGrid& grid) const {
    const vision::MergedGrid mg = checked_grid(grid);
    vision::SpanLayout s;
    s.real_token_id = config_.image_token_id;
    s.grid_h = mg.grid_h;
    s.grid_w = mg.grid_w;
    const std::size_t total = span_row_count(mg);
    s.role.reserve(total);
    s.lm_pos.reserve(total);
    for (unsigned r = 0; r < mg.grid_h; ++r) {
        for (unsigned c = 0; c < mg.grid_w; ++c) {
            s.role.push_back(vision::SpanLayout::Role::image);
            s.lm_pos.push_back({0U, r, c});
        }
        if (recipe_.row_newlines) {
            s.role.push_back(vision::SpanLayout::Role::newline);
            s.lm_pos.push_back({0U, r, mg.grid_w});
        }
    }
    return s;
}

vision::EncoderOptions VisionAdapter::device_options() const {
    vision::EncoderOptions o;
    o.host_projector = true;  // merge, RMSNorm and activation run on the host; linears go to DenseOps::linear
    return o;
}

std::vector<std::pair<vision::Tensor, vision::Tensor>> VisionAdapter::projector_linears() const {
    if (!bound_) return {};
    return {{proj0_w_, proj0_b_}, {proj2_w_, proj2_b_}};
}

unsigned VisionAdapter::max_encoder_rows() const {
    return config_.merge * config_.merge * config_.max_image_tokens;
}

}  // namespace strix::hy4
