#include "vision_adapter.hpp"

#include "strix/serve/json.hpp"
#include "strix/vision/host_math.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::nemochonk {
namespace {

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument("nemochonk vision: " + what); }

const char* filter_name(vision::Filter f) noexcept {
    switch (f) {
        case vision::Filter::bilinear: return "bilinear";
        case vision::Filter::bicubic: return "bicubic";
        case vision::Filter::lanczos: return "lanczos";
    }
    return "?";
}

const serve::Json& req_key(const serve::Json& obj, const char* key) {
    const serve::Json* v = obj.find(key);
    if (!v) bad(std::string("missing params.json key ") + key);
    return *v;
}

std::uint64_t req_uint(const serve::Json& obj, const char* key) {
    const serve::Json& v = req_key(obj, key);
    if (!v.is_number()) bad(std::string("expected number for ") + key);
    const double d = v.as_double();
    if (!std::isfinite(d) || d < 0.0 || std::floor(d) != d) bad(std::string("expected non-negative integer for ") + key);
    return static_cast<std::uint64_t>(d);
}

unsigned req_u32(const serve::Json& obj, const char* key) {
    const std::uint64_t n = req_uint(obj, key);
    if (n > std::numeric_limits<unsigned>::max()) bad(std::string("value out of range for ") + key);
    return static_cast<unsigned>(n);
}

bool req_bool(const serve::Json& obj, const char* key) {
    const serve::Json& v = req_key(obj, key);
    if (!v.is_bool()) bad(std::string("expected boolean for ") + key);
    return v.as_bool();
}

float req_float(const serve::Json& obj, const char* key) {
    const serve::Json& v = req_key(obj, key);
    if (!v.is_number()) bad(std::string("expected number for ") + key);
    const double d = v.as_double();
    if (!std::isfinite(d)) bad(std::string("non-finite value for ") + key);
    return static_cast<float>(d);
}

void check_shape(const vision::Tensor& t, std::size_t rows, std::size_t cols, const char* name, bool required = true) {
    if (!t) {
        if (required) bad(std::string("missing tensor ") + name);
        return;
    }
    if (t.rows != rows || t.cols != cols) bad(std::string("unexpected shape for ") + name);
}

// Concatenates row-major tensors vertically into owned FP32 storage: [sum(t.rows)][cols].
vision::Tensor concat_rows_owned(vision::EncoderWeights& w, std::initializer_list<vision::Tensor> parts,
                                 std::size_t expected_cols, const char* name) {
    std::size_t total_rows = 0;
    for (const auto& t : parts) {
        if (!t || t.cols != expected_cols) bad(std::string("invalid source tensor for ") + name);
        total_rows += t.rows;
    }
    std::vector<float> buf;
    buf.reserve(total_rows * expected_cols);
    for (const auto& t : parts) {
        const std::size_t n = t.size();
        for (std::size_t i = 0; i < n; ++i) buf.push_back(t.at(i));
    }
    auto& stored = w.owned.emplace_back(std::move(buf));
    return vision::Tensor{stored.data(), vision::Tensor::Type::f32, total_rows, expected_cols};
}

}  // namespace

void validate_vision_config(const VisionConfig& c) {
    if (c.num_hidden_layers == 0 || c.hidden_size == 0 || c.intermediate_size == 0 || c.num_attention_heads == 0)
        bad("zero transformer dimension");
    if (c.hidden_size % c.num_attention_heads != 0) bad("hidden_size must be divisible by num_attention_heads");
    const unsigned hd = c.head_dim();
    if (hd == 0 || hd % 4U != 0) bad("2D rotary requires head_dim divisible by 4");
    if (c.patch_size == 0 || c.num_channels == 0 || c.spatial_merge_size == 0) bad("zero patch/channel/merge size");
    if (c.image_size == 0 || c.max_image_size == 0) bad("zero image size");
    if (c.max_image_size < c.cell()) bad("max_image_size smaller than one merged cell");
    if (c.text_hidden_size == 0) bad("zero text_hidden_size");
    if (!std::isfinite(c.rope_theta) || !(c.rope_theta > 1.0F)) bad("invalid rope_theta");
    if (!std::isfinite(c.rms_norm_eps) || !(c.rms_norm_eps > 0.0F)) bad("invalid rms_norm_eps");
}

VisionConfig parse_vision_config(std::string_view params_json_text) {
    const serve::Json root = serve::parse_json(params_json_text);
    if (!root.is_object()) bad("params.json root must be an object");
    const serve::Json& ve = req_key(root, "vision_encoder");
    if (!ve.is_object()) bad("vision_encoder must be an object");

    const serve::Json& proj_id = req_key(ve, "mm_projector_id");
    if (!proj_id.is_string() || proj_id.as_string() != "patch_merge")
        bad("unsupported mm_projector_id (expected \"patch_merge\")");

    VisionConfig c;
    c.image_token_id = req_u32(ve, "image_token_id");
    c.image_break_token_id = req_u32(ve, "image_break_token_id");
    c.image_end_token_id = req_u32(ve, "image_end_token_id");
    c.num_hidden_layers = req_u32(ve, "num_hidden_layers");
    c.hidden_size = req_u32(ve, "hidden_size");
    c.intermediate_size = req_u32(ve, "intermediate_size");
    c.num_attention_heads = req_u32(ve, "num_attention_heads");
    c.patch_size = req_u32(ve, "patch_size");
    c.num_channels = req_u32(ve, "num_channels");
    c.image_size = req_u32(ve, "image_size");
    c.max_image_size = req_u32(ve, "max_image_size");
    c.rope_theta = req_float(ve, "rope_theta");
    c.spatial_merge_size = req_u32(ve, "spatial_merge_size");
    c.add_pre_mm_projector_layer_norm = req_bool(ve, "add_pre_mm_projector_layer_norm");
    c.adapter_bias = req_bool(ve, "adapter_bias");
    c.projector_gelu_tanh_approximate = req_bool(ve, "projector_gelu_tanh_approximate");

    if (const serve::Json* dim = root.find("dim")) {
        if (!dim->is_number()) bad("expected number for dim");
        c.text_hidden_size = req_u32(root, "dim");
    }
    if (const serve::Json* eps = root.find("norm_eps")) {
        if (!eps->is_number()) bad("expected number for norm_eps");
        c.rms_norm_eps = req_float(root, "norm_eps");
    }
    validate_vision_config(c);
    return c;
}

gguf::Limits vision_gguf_limits() {
    gguf::Limits lim;
    lim.max_retained_array_elements = 16;
    return lim;
}

VisionConfig parse_gguf_vision_config(const gguf::FileInfo& info, VisionRecipe* recipe_out) {
    auto req_meta = [&](const char* key) -> const gguf::MetadataEntry& {
        const auto* e = info.find_metadata(key);
        if (!e) bad(std::string("missing GGUF metadata key ") + key);
        return *e;
    };
    auto req_u32_g = [&](const char* key) -> unsigned {
        const auto& e = req_meta(key);
        std::uint64_t v = 0;
        if (e.unsigned_value) {
            v = *e.unsigned_value;
        } else if (e.signed_value && *e.signed_value >= 0) {
            v = static_cast<std::uint64_t>(*e.signed_value);
        } else {
            bad(std::string("expected unsigned integer for ") + key);
        }
        if (v > std::numeric_limits<unsigned>::max()) bad(std::string("value out of range for ") + key);
        return static_cast<unsigned>(v);
    };
    auto req_f32_g = [&](const char* key) -> float {
        const auto& e = req_meta(key);
        if (!e.floating_value) bad(std::string("expected float for ") + key);
        const double d = *e.floating_value;
        if (!std::isfinite(d)) bad(std::string("non-finite value for ") + key);
        return static_cast<float>(d);
    };
    auto req_str_g = [&](const char* key) -> const std::string& {
        const auto& e = req_meta(key);
        if (!e.string_value) bad(std::string("expected string for ") + key);
        return *e.string_value;
    };
    auto req_bool_g = [&](const char* key) -> bool {
        const auto& e = req_meta(key);
        if (!e.boolean_value) bad(std::string("expected boolean for ") + key);
        return *e.boolean_value;
    };

    if (req_str_g("general.architecture") != "clip") bad("expected general.architecture=clip");
    if (!req_bool_g("clip.has_vision_encoder")) bad("clip.has_vision_encoder is false");
    if (req_str_g("clip.projector_type") != "pixtral") bad("expected clip.projector_type=pixtral");

    VisionConfig c;
    c.image_token_id = 10U;
    c.image_break_token_id = 12U;
    c.image_end_token_id = 13U;
    c.num_hidden_layers = req_u32_g("clip.vision.block_count");
    c.hidden_size = req_u32_g("clip.vision.embedding_length");
    c.intermediate_size = req_u32_g("clip.vision.feed_forward_length");
    c.num_attention_heads = req_u32_g("clip.vision.attention.head_count");
    c.patch_size = req_u32_g("clip.vision.patch_size");
    c.num_channels = 3U;
    c.image_size = req_u32_g("clip.vision.image_size");
    if (const auto* pre = info.find_metadata("clip.vision.preproc_image_size")) {
        if (pre->unsigned_value && *pre->unsigned_value > 0)
            c.max_image_size = static_cast<unsigned>(*pre->unsigned_value);
        else if (pre->signed_value && *pre->signed_value > 0)
            c.max_image_size = static_cast<unsigned>(*pre->signed_value);
        else
            c.max_image_size = c.image_size;
    } else {
        c.max_image_size = c.image_size;
    }
    c.rope_theta = req_f32_g("clip.rope.freq_base");
    c.spatial_merge_size = req_u32_g("clip.vision.spatial_merge_size");
    c.rms_norm_eps = req_f32_g("clip.vision.attention.layer_norm_epsilon");
    c.text_hidden_size = req_u32_g("clip.vision.projection_dim");
    c.add_pre_mm_projector_layer_norm = false;
    c.adapter_bias = false;
    c.projector_gelu_tanh_approximate = true;
    for (const auto& t : info.tensors) {
        if (t.name == "mm.input_norm.weight") c.add_pre_mm_projector_layer_norm = true;
        if (t.name == "mm.1.bias" || t.name == "mm.2.bias") c.adapter_bias = true;
    }
    validate_vision_config(c);

    if (recipe_out) {
        VisionRecipe r;
        if (const auto* m = info.find_metadata("clip.vision.image_mean")) {
            if (m->floating_array.size() == 3U) {
                for (size_t i = 0; i < 3U; ++i) r.mean[i] = static_cast<float>(m->floating_array[i]);
            }
        }
        if (const auto* s = info.find_metadata("clip.vision.image_std")) {
            if (s->floating_array.size() == 3U) {
                for (size_t i = 0; i < 3U; ++i) r.stddev[i] = static_cast<float>(s->floating_array[i]);
            }
        }
        if (const auto* alg = info.find_metadata("clip.vision.image_resize_algo"); alg && alg->string_value) {
            if (*alg->string_value == "bilinear") r.resampler = {vision::Filter::bilinear, true};
            else r.resampler = {vision::Filter::bicubic, true};
        }
        r.swiglu_gate_first = true;
        r.rope_pairing = vision::EncoderConfig::RopePairing::adjacent;
        r.merge_row_major = true;
        r.pixels_bf16 = false;
        *recipe_out = r;
    }
    return c;
}

std::vector<weight::TensorSpec> vision_tensor_specs(const VisionConfig& c) {
    validate_vision_config(c);
    constexpr std::string_view kDtype = "BF16";
    const std::uint64_t H = c.hidden_size;
    const std::uint64_t M = c.intermediate_size;
    const std::uint64_t P = c.patch_size;
    const std::uint64_t C = c.num_channels;
    const std::uint64_t D = c.text_hidden_size;
    const std::uint64_t merge_in = c.merge_input_size();

    std::vector<weight::TensorSpec> specs;
    specs.reserve(6U + std::size_t{c.num_hidden_layers} * 9U + (c.adapter_bias ? 2U : 0U));
    specs.push_back({"vision_encoder.patch_conv.weight", kDtype, {H, C, P, P}});
    specs.push_back({"vision_encoder.ln_pre.weight", kDtype, {H}});
    for (unsigned l = 0; l < c.num_hidden_layers; ++l) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        specs.push_back({p + "attention_norm.weight", kDtype, {H}});
        specs.push_back({p + "attention.wq.weight", kDtype, {H, H}});
        specs.push_back({p + "attention.wk.weight", kDtype, {H, H}});
        specs.push_back({p + "attention.wv.weight", kDtype, {H, H}});
        specs.push_back({p + "attention.wo.weight", kDtype, {H, H}});
        specs.push_back({p + "ffn_norm.weight", kDtype, {H}});
        specs.push_back({p + "feed_forward.w1.weight", kDtype, {M, H}});
        specs.push_back({p + "feed_forward.w2.weight", kDtype, {H, M}});
        specs.push_back({p + "feed_forward.w3.weight", kDtype, {M, H}});
    }
    if (c.add_pre_mm_projector_layer_norm) specs.push_back({"pre_mm_projector_norm.weight", kDtype, {H}});
    specs.push_back({"patch_merger.merging_layer.weight", kDtype, {H, merge_in}});
    specs.push_back({"vision_language_adapter.w_in.weight", kDtype, {D, H}});
    if (c.adapter_bias) specs.push_back({"vision_language_adapter.w_in.bias", kDtype, {D}});
    specs.push_back({"vision_language_adapter.w_out.weight", kDtype, {D, D}});
    if (c.adapter_bias) specs.push_back({"vision_language_adapter.w_out.bias", kDtype, {D}});
    return specs;
}

std::string VisionRecipe::id() const {
    const auto bits = [](float v) { return std::bit_cast<std::uint32_t>(v); };
    char text[224];
    std::snprintf(text, sizeof text, "m%08x,%08x,%08x-s%08x,%08x,%08x-%s%s-g%d-p%d-mr%d-b%d", bits(mean[0]),
                  bits(mean[1]), bits(mean[2]), bits(stddev[0]), bits(stddev[1]), bits(stddev[2]),
                  filter_name(resampler.filter), resampler.antialias ? "-aa" : "", swiglu_gate_first ? 1 : 0,
                  rope_pairing == vision::EncoderConfig::RopePairing::half ? 0 : 1, merge_row_major ? 1 : 0,
                  pixels_bf16 ? 1 : 0);
    return text;
}

VisionAdapter::VisionAdapter(VisionConfig config, std::string weights_sha256_hex, VisionRecipe recipe)
    : config_(std::move(config)), sha_(std::move(weights_sha256_hex)), recipe_(recipe) {
    validate_vision_config(config_);
    if (sha_.size() != 64) bad("weights digest must be 64 hex characters");
    for (const float m : recipe_.mean)
        if (!std::isfinite(m)) bad("recipe mean is non-finite");
    for (const float s : recipe_.stddev)
        if (!(s > 0.0F) || !std::isfinite(s)) bad("recipe std must be finite and positive");
}

vision::EncoderConfig VisionAdapter::config() const {
    vision::EncoderConfig c;
    c.layers = config_.num_hidden_layers;
    c.width = config_.hidden_size;
    c.heads = config_.num_attention_heads;
    c.mlp_width = config_.intermediate_size;
    c.norm = vision::EncoderConfig::Norm::rmsnorm;
    c.eps = config_.rms_norm_eps;
    c.mlp = vision::EncoderConfig::Mlp::swiglu;
    c.swiglu_limit = 0.0F;
    c.swiglu_gate_first = recipe_.swiglu_gate_first;
    c.qkv_bias = false;
    c.out_bias = false;
    c.mlp_bias = false;
    c.patch_bias = false;
    c.pos = vision::EncoderConfig::Pos::rope2d;
    c.rope_theta = config_.rope_theta;
    c.rope_pairing = recipe_.rope_pairing;
    c.patch = config_.patch_size;
    c.temporal = 1;
    c.channels = config_.num_channels;
    c.embed_norm = true;   // vision_encoder.ln_pre.weight
    c.final_norm = false;  // pre_mm_projector_norm.weight runs in project()
    return c;
}

std::string VisionAdapter::identity() const {
    return "nemochonk-flash-vision/" + sha_ + "/" + recipe_.id();
}

vision::ResizeRule VisionAdapter::resize() const {
    vision::ResizeRule r;
    const unsigned cell = config_.cell();
    r.multiple = cell;
    r.min_pixels = std::uint64_t{cell} * cell;
    r.max_pixels = std::uint64_t{config_.max_image_size} * config_.max_image_size;
    r.max_rows = config_.max_grid_tokens();
    r.max_aspect = 0.0F;
    return r;
}

vision::Size VisionAdapter::target(int width, int height) const {
    if (width <= 0 || height <= 0) bad("empty image");
    const double max_side = static_cast<double>(config_.max_image_size);
    double w = static_cast<double>(width);
    double h = static_cast<double>(height);
    if (w > max_side || h > max_side) {
        const double scale = std::min(max_side / w, max_side / h);
        w *= scale;
        h *= scale;
    }
    const unsigned cell = config_.cell();
    const unsigned cw = std::max(cell, (static_cast<unsigned>(std::ceil(w)) + cell - 1U) / cell * cell);
    const unsigned ch = std::max(cell, (static_cast<unsigned>(std::ceil(h)) + cell - 1U) / cell * cell);
    const unsigned cap = (config_.max_image_size / cell) * cell;
    return {static_cast<int>(std::min(cw, cap)), static_cast<int>(std::min(ch, cap))};
}

std::uint64_t VisionAdapter::rows_for_size(int width, int height) const {
    const vision::Size t = target(width, height);
    const unsigned cell = config_.cell();
    return std::uint64_t{static_cast<unsigned>(t.height) / cell} * (static_cast<unsigned>(t.width) / cell);
}

vision::MergedGrid VisionAdapter::checked_grid(const vision::PatchGrid& grid) const {
    return vision::checked_merged_grid(grid, config_.spatial_merge_size, config_.max_grid_tokens(), false);
}

vision::PatchGrid VisionAdapter::patches(const vision::Image& image) const {
    if (image.width <= 0 || image.height <= 0 || image.rgb.size() != image.pixels() * 3U) bad("empty image");
    const vision::Size t = target(image.width, image.height);
    vision::check_grid_axes(static_cast<std::uint64_t>(t.height) / config_.patch_size,
                            static_cast<std::uint64_t>(t.width) / config_.patch_size);
    const vision::Image resized =
        (image.width == t.width && image.height == t.height) ? image : vision::resize(image, t.width, t.height, recipe_.resampler);
    const std::vector<float> pixels =
        vision::normalize_div255(resized, recipe_.mean, recipe_.stddev, recipe_.pixels_bf16);
    const float* frame = pixels.data();
    vision::PatchSpec spec;
    spec.patch = static_cast<int>(config_.patch_size);
    spec.temporal = 1;
    spec.merge = 1;  // raster patch order; 2x2 merge runs in project()
    vision::Patches p = vision::patchify(std::span<const float* const>(&frame, 1), t.height, t.width, spec);

    vision::PatchGrid g;
    g.grid_h = static_cast<unsigned>(p.grid_h);
    g.grid_w = static_cast<unsigned>(p.grid_w);
    g.rows = g.grid_h * g.grid_w;
    g.patch_dim = static_cast<unsigned>(p.feature);
    g.data = std::move(p.data);
    g.y.resize(g.rows);
    g.x.resize(g.rows);
    for (unsigned r = 0; r < g.rows; ++r) {
        g.y[r] = static_cast<std::uint16_t>(r / g.grid_w);
        g.x[r] = static_cast<std::uint16_t>(r % g.grid_w);
    }
    (void)checked_grid(g);
    return g;
}

void VisionAdapter::bind(vision::WeightSource& s, vision::EncoderWeights& w) {
    w = {};
    const std::size_t H = config_.hidden_size;
    const std::size_t M = config_.intermediate_size;
    const std::size_t P = std::size_t{config_.num_channels} * config_.patch_size * config_.patch_size;
    const std::size_t D = config_.text_hidden_size;
    const std::size_t merge_in = config_.merge_input_size();

    w.patch_w = s.tensor("vision_encoder.patch_conv.weight");
    check_shape(w.patch_w, H, P, "vision_encoder.patch_conv.weight");

    w.embed_norm_w = s.tensor("vision_encoder.ln_pre.weight");
    check_shape(w.embed_norm_w, H, 1, "vision_encoder.ln_pre.weight");

    w.blocks.resize(config_.num_hidden_layers);
    for (unsigned l = 0; l < config_.num_hidden_layers; ++l) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        vision::BlockWeights& b = w.blocks[l];
        b.norm1_w = s.tensor(p + "attention_norm.weight");
        check_shape(b.norm1_w, H, 1, "attention_norm.weight");

        const vision::Tensor wq = s.tensor(p + "attention.wq.weight");
        const vision::Tensor wk = s.tensor(p + "attention.wk.weight");
        const vision::Tensor wv = s.tensor(p + "attention.wv.weight");
        check_shape(wq, H, H, "attention.wq.weight");
        check_shape(wk, H, H, "attention.wk.weight");
        check_shape(wv, H, H, "attention.wv.weight");
        b.qkv_w = concat_rows_owned(w, {wq, wk, wv}, H, "qkv_w");

        b.out_w = s.tensor(p + "attention.wo.weight");
        check_shape(b.out_w, H, H, "attention.wo.weight");

        b.norm2_w = s.tensor(p + "ffn_norm.weight");
        check_shape(b.norm2_w, H, 1, "ffn_norm.weight");

        const vision::Tensor w1 = s.tensor(p + "feed_forward.w1.weight");
        const vision::Tensor w3 = s.tensor(p + "feed_forward.w3.weight");
        check_shape(w1, M, H, "feed_forward.w1.weight");
        check_shape(w3, M, H, "feed_forward.w3.weight");
        b.mlp1_w = concat_rows_owned(w, {w1, w3}, H, "mlp1_w");

        b.mlp2_w = s.tensor(p + "feed_forward.w2.weight");
        check_shape(b.mlp2_w, H, M, "feed_forward.w2.weight");
    }

    if (config_.add_pre_mm_projector_layer_norm) {
        pre_norm_w_ = s.tensor("pre_mm_projector_norm.weight");
        check_shape(pre_norm_w_, H, 1, "pre_mm_projector_norm.weight");
    } else {
        pre_norm_w_ = {};
    }
    merge_w_ = s.tensor("patch_merger.merging_layer.weight");
    check_shape(merge_w_, H, merge_in, "patch_merger.merging_layer.weight");
    adapter_w_in_ = s.tensor("vision_language_adapter.w_in.weight");
    check_shape(adapter_w_in_, D, H, "vision_language_adapter.w_in.weight");
    adapter_w_out_ = s.tensor("vision_language_adapter.w_out.weight");
    check_shape(adapter_w_out_, D, D, "vision_language_adapter.w_out.weight");
    if (config_.adapter_bias) {
        adapter_b_in_ = s.tensor("vision_language_adapter.w_in.bias");
        adapter_b_out_ = s.tensor("vision_language_adapter.w_out.bias");
        check_shape(adapter_b_in_, D, 1, "vision_language_adapter.w_in.bias");
        check_shape(adapter_b_out_, D, 1, "vision_language_adapter.w_out.bias");
    } else {
        adapter_b_in_ = {};
        adapter_b_out_ = {};
    }
}

void VisionAdapter::bind_gguf(vision::WeightSource& s, vision::EncoderWeights& w) {
    w = {};
    const std::size_t H = config_.hidden_size;
    const std::size_t M = config_.intermediate_size;
    const std::size_t P = std::size_t{config_.num_channels} * config_.patch_size * config_.patch_size;
    const std::size_t D = config_.text_hidden_size;
    const std::size_t merge_in = config_.merge_input_size();

    w.patch_w = s.tensor("v.patch_embd.weight");
    check_shape(w.patch_w, H, P, "v.patch_embd.weight");

    w.embed_norm_w = s.tensor("v.pre_ln.weight");
    check_shape(w.embed_norm_w, H, 1, "v.pre_ln.weight");

    w.blocks.resize(config_.num_hidden_layers);
    for (unsigned l = 0; l < config_.num_hidden_layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        vision::BlockWeights& b = w.blocks[l];
        b.norm1_w = s.tensor(p + "ln1.weight");
        check_shape(b.norm1_w, H, 1, "ln1.weight");

        const vision::Tensor wq = s.tensor(p + "attn_q.weight");
        const vision::Tensor wk = s.tensor(p + "attn_k.weight");
        const vision::Tensor wv = s.tensor(p + "attn_v.weight");
        check_shape(wq, H, H, "attn_q.weight");
        check_shape(wk, H, H, "attn_k.weight");
        check_shape(wv, H, H, "attn_v.weight");
        b.qkv_w = concat_rows_owned(w, {wq, wk, wv}, H, "qkv_w");

        b.out_w = s.tensor(p + "attn_out.weight");
        check_shape(b.out_w, H, H, "attn_out.weight");

        b.norm2_w = s.tensor(p + "ln2.weight");
        check_shape(b.norm2_w, H, 1, "ln2.weight");

        const vision::Tensor w1 = s.tensor(p + "ffn_gate.weight");
        const vision::Tensor w3 = s.tensor(p + "ffn_up.weight");
        check_shape(w1, M, H, "ffn_gate.weight");
        check_shape(w3, M, H, "ffn_up.weight");
        b.mlp1_w = concat_rows_owned(w, {w1, w3}, H, "mlp1_w");

        b.mlp2_w = s.tensor(p + "ffn_down.weight");
        check_shape(b.mlp2_w, H, M, "ffn_down.weight");
    }

    if (config_.add_pre_mm_projector_layer_norm) {
        pre_norm_w_ = s.tensor("mm.input_norm.weight");
        check_shape(pre_norm_w_, H, 1, "mm.input_norm.weight");
    } else {
        pre_norm_w_ = {};
    }
    merge_w_ = s.tensor("mm.patch_merger.weight");
    check_shape(merge_w_, H, merge_in, "mm.patch_merger.weight");
    adapter_w_in_ = s.tensor("mm.1.weight");
    check_shape(adapter_w_in_, D, H, "mm.1.weight");
    adapter_w_out_ = s.tensor("mm.2.weight");
    check_shape(adapter_w_out_, D, D, "mm.2.weight");
    if (config_.adapter_bias) {
        adapter_b_in_ = s.tensor("mm.1.bias");
        adapter_b_out_ = s.tensor("mm.2.bias");
        check_shape(adapter_b_in_, D, 1, "mm.1.bias");
        check_shape(adapter_b_out_, D, 1, "mm.2.bias");
    } else {
        adapter_b_in_ = {};
        adapter_b_out_ = {};
    }
}

void VisionAdapter::project(vision::EncoderOutput& hidden, const vision::PatchGrid& grid, vision::DenseOps& dense,
                            vision::ProjectedRows& out) {
    if (!merge_w_ || !adapter_w_in_ || !adapter_w_out_) bad("project() before bind()");
    const vision::MergedGrid mg = checked_grid(grid);
    const unsigned H = config_.hidden_size;
    const unsigned D = config_.text_hidden_size;
    const unsigned R = config_.spatial_merge_size;
    const unsigned tokens = mg.tokens;
    const std::size_t merge_in = config_.merge_input_size();

    if (hidden.width != H || hidden.rows != grid.rows || hidden.hidden.size() != std::size_t{hidden.rows} * H)
        bad("encoder output does not match patch grid");

    // 1. Optional pre_mm_projector_norm (RMSNorm without bias).
    std::vector<float> normed;
    const float* patch_rows = hidden.hidden.data();
    if (config_.add_pre_mm_projector_layer_norm) {
        std::vector<float> wv(H);
        for (unsigned i = 0; i < H; ++i) wv[i] = pre_norm_w_.at(i);
        normed.resize(std::size_t{hidden.rows} * H);
        vision::norm_rows(hidden.hidden.data(), hidden.rows, H, wv.data(), nullptr, config_.rms_norm_eps,
                          /*center=*/false, normed.data());
        patch_rows = normed.data();
    }

    // 2. Spatial R x R patch merge (channel-major F.unfold: slot = dy * R + dx, feature = c * R * R + slot).
    std::vector<float> merged(std::size_t{tokens} * merge_in);
    for (unsigned my = 0; my < mg.grid_h; ++my) {
        for (unsigned mx = 0; mx < mg.grid_w; ++mx) {
            float* dst = merged.data() + (std::size_t{my} * mg.grid_w + mx) * merge_in;
            for (unsigned dy = 0; dy < R; ++dy) {
                for (unsigned dx = 0; dx < R; ++dx) {
                    const unsigned slot = recipe_.merge_row_major ? (dy * R + dx) : (dx * R + dy);
                    const unsigned py = my * R + dy;
                    const unsigned px = mx * R + dx;
                    const float* src = patch_rows + (std::size_t{py} * grid.grid_w + px) * H;
                    for (unsigned c = 0; c < H; ++c)
                        dst[std::size_t{c} * R * R + slot] = src[c];
                }
            }
        }
    }

    // 3. patch_merger.merging_layer: [tokens][R*R*H] -> [tokens][H]
    std::vector<float> merged_proj(std::size_t{tokens} * H);
    dense.linear(merge_w_, {}, merged.data(), tokens, merged_proj.data());

    // 4. vision_language_adapter.w_in: [tokens][H] -> [tokens][D]
    std::vector<float> mid(std::size_t{tokens} * D);
    dense.linear(adapter_w_in_, adapter_b_in_, merged_proj.data(), tokens, mid.data());

    // 5. Activation (GELU tanh approximate when projector_gelu_tanh_approximate is true).
    const vision::Activation act =
        config_.projector_gelu_tanh_approximate ? vision::Activation::gelu_tanh : vision::Activation::gelu;
    for (float& v : mid) v = vision::activate(act, v);

    // 6. vision_language_adapter.w_out: [tokens][D] -> [tokens][D]
    std::vector<float> out_f32(std::size_t{tokens} * D);
    dense.linear(adapter_w_out_, adapter_b_out_, mid.data(), tokens, out_f32.data());

    out = {};
    out.rows = tokens;
    out.width = D;
    out.bf16 = vision::to_bf16_rows(out_f32.data(), out_f32.size());
}

vision::SpanLayout VisionAdapter::layout(const vision::PatchGrid& grid) const {
    const vision::MergedGrid mg = checked_grid(grid);
    vision::SpanLayout s;
    s.grid_h = mg.grid_h;
    s.grid_w = mg.grid_w;
    s.real_token_id = config_.image_token_id;
    s.role.assign(mg.tokens, vision::SpanLayout::Role::image);
    s.lm_pos.resize(mg.tokens);
    for (std::uint32_t i = 0; i < mg.tokens; ++i) s.lm_pos[i] = {i, 0U, 0U};
    return s;
}

std::vector<std::pair<vision::Tensor, vision::Tensor>> VisionAdapter::projector_linears() const {
    if (!merge_w_) return {};
    return {{merge_w_, {}}, {adapter_w_in_, adapter_b_in_}, {adapter_w_out_, adapter_b_out_}};
}

unsigned VisionAdapter::max_encoder_rows() const {
    const std::uint64_t r = std::uint64_t{config_.max_grid_tokens()} * config_.spatial_merge_size * config_.spatial_merge_size;
    return r > 0x7FFFFFFFULL ? 0U : static_cast<unsigned>(r);
}

std::vector<std::uint32_t> build_image_prompt_tokens(unsigned grid_h, unsigned grid_w, const VisionConfig& cfg) {
    if (grid_h == 0 || grid_w == 0) bad("empty merged grid for image prompt tokens");
    std::vector<std::uint32_t> ids;
    ids.reserve(std::size_t{grid_h} * (std::size_t{grid_w} + 1U));
    for (unsigned y = 0; y < grid_h; ++y) {
        for (unsigned x = 0; x < grid_w; ++x) ids.push_back(cfg.image_token_id);
        ids.push_back(y + 1U < grid_h ? cfg.image_break_token_id : cfg.image_end_token_id);
    }
    return ids;
}

weight::Status open_vision_lookup(const std::string& checkpoint_dir, const VisionConfig& cfg,
                                  weight::TensorLookup& out) {
    const auto specs = vision_tensor_specs(cfg);
    weight::TensorSchema schema;
    schema.container = weight::Container::safetensors;
    schema.version = "safetensors@1";
    schema.tensors = specs;
    const std::string index_path = (std::filesystem::path(checkpoint_dir) / "consolidated.safetensors.index.json").string();
    return out.open_safetensors_index(index_path, schema, kVisionTensorPrefixes);
}

}  // namespace strix::nemochonk
