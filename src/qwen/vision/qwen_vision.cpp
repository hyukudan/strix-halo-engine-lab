#include "qwen_vision.hpp"

#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/vision/gguf_projector.hpp"
#include "strix/vision/image.hpp"
#include "strix/weight/tensor_access.hpp"
#include "vision/encoder_layout.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>

namespace strix::qwen_vision {
namespace {

[[noreturn]] void bad(const std::string& what) { throw std::invalid_argument("qwen vision: " + what); }
void require(bool ok, const std::string& what) {
    if (!ok) bad(what);
}

const char* filter_name(vision::Filter f) {
    switch (f) {
        case vision::Filter::bilinear: return "bilinear";
        case vision::Filter::bicubic: return "bicubic";
        case vision::Filter::lanczos: return "lanczos";
    }
    return "?";
}

void expect_shape(const vision::Tensor& t, std::size_t rows, std::size_t cols, const std::string& name) {
    if (!t || t.rows != rows || t.cols != cols) bad("tensor shape of " + name + " differs from the configuration");
}

// torch.linspace(0, end, steps) in FP32: the first half counts up from 0, the second half down from `end`.
float linspace_at(unsigned i, unsigned steps, float end) {
    if (steps <= 1U) return 0.0F;
    const float step = end / static_cast<float>(steps - 1U);
    if (i < steps / 2U) return static_cast<float>(i) * step;
    return end - static_cast<float>(steps - 1U - i) * step;
}

}  // namespace

gguf::Limits vision_gguf_limits() {
    gguf::Limits limits;
    limits.max_retained_array_elements = 256;  // image mean / std and the per-layer DeepStack flags
    return limits;
}

VisionConfig validate_vision(const gguf::FileInfo& info) {
    const vision::GgufProjector fields{info, require};
    fields.validate_type("qwen3vl_merger");
    require(fields.flag("clip.use_gelu") && !fields.flag("clip.use_silu"), "the MLP activation must be GELU (clip.use_gelu)");

    VisionConfig c;
    fields.read_dimensions(c);
    c.merge = fields.u32("clip.vision.spatial_merge_size");
    c.eps = fields.f32("clip.vision.attention.layer_norm_epsilon");
    c.mean = fields.rgb("clip.vision.image_mean", vision::GgufProjector::Channels::rgb);
    c.stddev = fields.rgb("clip.vision.image_std", vision::GgufProjector::Channels::rgb);
    if (const auto* deep = info.find_metadata("clip.vision.is_deepstack_layers")) {
        require(deep->array_length.has_value() && deep->unsigned_array.size() == *deep->array_length,
                "clip.vision.is_deepstack_layers must be a boolean array");
        for (const auto v : deep->unsigned_array) require(v == 0, "DeepStack layers are not supported by this tower");
    }

    fields.validate_dimensions(c);
    require(std::isfinite(c.eps) && c.eps > 0.0F && c.eps < 1e-2F, "norm epsilon is out of range");
    for (std::size_t i = 0; i < 3; ++i)
        require(std::isfinite(c.mean[i]) && std::isfinite(c.stddev[i]) && c.stddev[i] > 0.0F, "image mean / std is out of range");

    const auto have = fields.tensors();
    const auto pos_it = have.find("v.position_embd.weight");
    require(pos_it != have.end(), "missing tensor v.position_embd.weight");
    const auto& pos_dims = pos_it->second->dimensions;
    require(pos_dims.size() == 2 && pos_dims[0] == c.width, "v.position_embd.weight shape");
    const auto grid = static_cast<std::uint64_t>(std::llround(std::sqrt(static_cast<double>(pos_dims[1]))));
    require(grid > 0 && grid <= 1024 && grid * grid == pos_dims[1], "the learned position table must be square");
    c.pos_grid = static_cast<std::uint32_t>(grid);

    const std::uint64_t W = c.width, M = c.mlp_width, P = c.projection, C = c.merged_width();
    std::map<std::string, std::vector<std::uint64_t>> expected;
    expected["v.patch_embd.weight"] = {c.patch, c.patch, 3, W};
    expected["v.patch_embd.weight.1"] = {c.patch, c.patch, 3, W};
    expected["v.patch_embd.bias"] = {W};
    expected["v.position_embd.weight"] = {W, grid * grid};
    expected["v.post_ln.weight"] = {W};
    expected["v.post_ln.bias"] = {W};
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        expected[p + "ln1.weight"] = {W};
        expected[p + "ln1.bias"] = {W};
        expected[p + "ln2.weight"] = {W};
        expected[p + "ln2.bias"] = {W};
        expected[p + "attn_qkv.weight"] = {W, 3U * W};
        expected[p + "attn_qkv.bias"] = {3U * W};
        expected[p + "attn_out.weight"] = {W, W};
        expected[p + "attn_out.bias"] = {W};
        expected[p + "ffn_up.weight"] = {W, M};
        expected[p + "ffn_up.bias"] = {M};
        expected[p + "ffn_down.weight"] = {M, W};
        expected[p + "ffn_down.bias"] = {W};
    }
    expected["mm.0.weight"] = {C, C};
    expected["mm.0.bias"] = {C};
    expected["mm.2.weight"] = {C, P};
    expected["mm.2.bias"] = {P};
    for (const auto& [name, dims] : expected) {
        const auto it = have.find(name);
        require(it != have.end(), "missing tensor " + name);
        require(it->second->dimensions == dims, "tensor " + name + " has an unexpected shape");
    }
    for (const auto& t : info.tensors) require(expected.find(t.name) != expected.end(), "unexpected tensor " + t.name);
    return c;
}

LanguageBinding qwen4_35b_a3b_binding() {
    namespace md = model_data::qwen4_35b_a3b;
    LanguageBinding b;
    b.hidden = static_cast<std::uint32_t>(md::dims::hidden);
    b.vocab = static_cast<std::uint32_t>(md::dims::vocab);
    b.image_token = static_cast<std::uint32_t>(md::vision::image_token_id);
    b.vision_start = static_cast<std::uint32_t>(md::vision::vision_start_token_id);
    b.vision_end = static_cast<std::uint32_t>(md::vision::vision_end_token_id);
    b.mrope.sections = {static_cast<unsigned>(md::rope::sections[0]), static_cast<unsigned>(md::rope::sections[1]),
                        static_cast<unsigned>(md::rope::sections[2])};
    b.mrope.interleaved = md::rope::interleaved;
    // The sections cover every rotary frequency of the partial rotary width.
    static_assert(md::rope::sections[0] + md::rope::sections[1] + md::rope::sections[2] == md::rope::dimension / 2);
    return b;
}

void require_vision_matches_language(const VisionConfig& vision, const LanguageBinding& lm) {
    require(vision.projection == lm.hidden, "projection width differs from the language hidden size");
    for (const std::uint32_t id : {lm.image_token, lm.vision_start, lm.vision_end})
        require(id < lm.vocab, "a vision token id is outside the vocabulary");
}

void require_qwen4_35b_a3b_tower(const VisionConfig& v) {
    namespace vs = model_data::qwen4_35b_a3b::vision;
    require(v.layers == vs::depth && v.width == vs::hidden_size && v.heads == vs::num_heads &&
                v.mlp_width == vs::intermediate_size && v.patch == vs::patch_size && v.merge == vs::spatial_merge_size &&
                std::uint64_t{v.pos_grid} * v.pos_grid == static_cast<std::uint64_t>(vs::num_position_embeddings) &&
                v.projection == vs::out_hidden_size,
            "the projector file is not the Qwen4 35B-A3B tower (models/qwen4-35b-a3b.toml [vision])");
}

LanguageBinding qwen3_8_27b_binding() {
    namespace md = model_data::qwen3_8_27b;
    LanguageBinding b;
    b.hidden = static_cast<std::uint32_t>(md::dims::hidden);
    b.vocab = static_cast<std::uint32_t>(md::dims::vocab);
    b.image_token = 248056U;
    b.vision_start = 248053U;
    b.vision_end = 248054U;
    b.mrope.sections = {11U, 11U, 10U};
    b.mrope.interleaved = true;
    static_assert(11U + 11U + 10U == md::attention::full::rope_dim / 2);
    return b;
}

VisionConfig qwen3_8_27b_tower_config() {
    VisionConfig c;
    c.layers = 27U;
    c.width = 1152U;
    c.heads = 16U;
    c.mlp_width = 4304U;
    c.patch = 16U;
    c.merge = 2U;
    c.pos_grid = 48U;  // 48 * 48 = 2304
    c.projection = static_cast<std::uint32_t>(model_data::qwen3_8_27b::dims::hidden);
    c.eps = 1e-6F;
    c.mean = {0.5F, 0.5F, 0.5F};
    c.stddev = {0.5F, 0.5F, 0.5F};
    return c;
}

void require_qwen3_8_27b_tower(const VisionConfig& v) {
    const VisionConfig e = qwen3_8_27b_tower_config();
    require(v.layers == e.layers && v.width == e.width && v.heads == e.heads && v.mlp_width == e.mlp_width &&
                v.patch == e.patch && v.merge == e.merge && v.pos_grid == e.pos_grid && v.projection == e.projection,
            "the projector file is not the Qwen3.8-27B tower (config.json vision_config)");
}

namespace {

gguf::MetadataEntry meta_str(std::string key, std::string value) {
    gguf::MetadataEntry e;
    e.key = std::move(key);
    e.type = gguf::ValueType::string;
    e.string_value = std::move(value);
    return e;
}
gguf::MetadataEntry meta_u32(std::string key, std::uint32_t value) {
    gguf::MetadataEntry e;
    e.key = std::move(key);
    e.type = gguf::ValueType::uint32;
    e.unsigned_value = value;
    return e;
}
gguf::MetadataEntry meta_f32(std::string key, float value) {
    gguf::MetadataEntry e;
    e.key = std::move(key);
    e.type = gguf::ValueType::float32;
    e.floating_value = value;
    return e;
}
gguf::MetadataEntry meta_bool(std::string key, bool value) {
    gguf::MetadataEntry e;
    e.key = std::move(key);
    e.type = gguf::ValueType::boolean;
    e.boolean_value = value;
    return e;
}
gguf::MetadataEntry meta_rgb(std::string key, const std::array<float, 3>& rgb) {
    gguf::MetadataEntry e;
    e.key = std::move(key);
    e.type = gguf::ValueType::array;
    e.array_element_type = gguf::ValueType::float32;
    e.array_length = 3U;
    e.floating_array = {rgb[0], rgb[1], rgb[2]};
    return e;
}

struct SafetensorsMapEntry {
    std::string st_name;
    std::string gguf_name;
    std::vector<std::uint64_t> st_extents;    // PyTorch [out, in...] order
    std::vector<std::uint64_t> gguf_dims;     // ggml fastest-first order
};

vision::GgufWeights load_qwen_vision_safetensors_impl(std::shared_ptr<const weight::Source> source,
                                                      const VisionConfig& c) {
    require(source != nullptr, "empty safetensors source");
    require(c.layers > 0 && c.width > 0 && c.heads > 0 && c.mlp_width > 0 && c.patch > 0 && c.merge > 0 &&
                c.pos_grid > 0 && c.projection > 0 && std::isfinite(c.eps) && c.eps > 0.0F,
            "incomplete expected tower configuration");
    const std::uint64_t W = c.width, M = c.mlp_width, P = c.projection, C = c.merged_width();
    const std::uint64_t G2 = std::uint64_t{c.pos_grid} * c.pos_grid, PP = std::uint64_t{c.patch} * c.patch;

    std::vector<weight::TensorSpec> specs;
    std::vector<SafetensorsMapEntry> direct;
    const auto add = [&](std::string st, std::string g, std::vector<std::uint64_t> st_ext, std::vector<std::uint64_t> g_dims) {
        specs.push_back({st, "BF16", st_ext});
        direct.push_back({std::move(st), std::move(g), std::move(st_ext), std::move(g_dims)});
    };
    const std::string kPatchWeight = "model.visual.patch_embed.proj.weight";
    specs.push_back({kPatchWeight, "BF16", {W, 3U, 2U, c.patch, c.patch}});
    add("model.visual.patch_embed.proj.bias", "v.patch_embd.bias", {W}, {W});
    add("model.visual.pos_embed.weight", "v.position_embd.weight", {G2, W}, {W, G2});
    add("model.visual.merger.norm.weight", "v.post_ln.weight", {W}, {W});
    add("model.visual.merger.norm.bias", "v.post_ln.bias", {W}, {W});
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        const std::string sp = "model.visual.blocks." + std::to_string(l) + ".";
        const std::string gp = "v.blk." + std::to_string(l) + ".";
        add(sp + "norm1.weight", gp + "ln1.weight", {W}, {W});
        add(sp + "norm1.bias", gp + "ln1.bias", {W}, {W});
        add(sp + "norm2.weight", gp + "ln2.weight", {W}, {W});
        add(sp + "norm2.bias", gp + "ln2.bias", {W}, {W});
        add(sp + "attn.qkv.weight", gp + "attn_qkv.weight", {3U * W, W}, {W, 3U * W});
        add(sp + "attn.qkv.bias", gp + "attn_qkv.bias", {3U * W}, {3U * W});
        add(sp + "attn.proj.weight", gp + "attn_out.weight", {W, W}, {W, W});
        add(sp + "attn.proj.bias", gp + "attn_out.bias", {W}, {W});
        add(sp + "mlp.linear_fc1.weight", gp + "ffn_up.weight", {M, W}, {W, M});
        add(sp + "mlp.linear_fc1.bias", gp + "ffn_up.bias", {M}, {M});
        add(sp + "mlp.linear_fc2.weight", gp + "ffn_down.weight", {W, M}, {M, W});
        add(sp + "mlp.linear_fc2.bias", gp + "ffn_down.bias", {W}, {W});
    }
    add("model.visual.merger.linear_fc1.weight", "mm.0.weight", {C, C}, {C, C});
    add("model.visual.merger.linear_fc1.bias", "mm.0.bias", {C}, {C});
    add("model.visual.merger.linear_fc2.weight", "mm.2.weight", {P, C}, {C, P});
    add("model.visual.merger.linear_fc2.bias", "mm.2.bias", {P}, {P});

    weight::TensorLookup lookup;
    const weight::TensorSchema schema{weight::Container::safetensors, "safetensors@1", specs, {}};
    if (const auto status = lookup.open_safetensors(std::move(source), schema); !status)
        bad("safetensors tower: " + status.detail);

    // Budget guard before allocating the unpacked BF16 payload.
    constexpr std::uint64_t kMaxPayloadBytes = std::uint64_t{4} << 30U;
    std::uint64_t total = 0;
    const auto align32 = [](std::uint64_t v) { return (v + 31ULL) & ~31ULL; };
    const auto add_bytes = [&](std::uint64_t n) {
        const std::uint64_t next = align32(n);
        if (next > kMaxPayloadBytes - total) bad("safetensors tower exceeds host budget");
        const std::uint64_t off = total;
        total += next;
        return off;
    };

    gguf::FileInfo info;
    info.metadata = {
        meta_str("general.architecture", "clip"),
        meta_str("clip.projector_type", "qwen3vl_merger"),
        meta_bool("clip.has_vision_encoder", true),
        meta_bool("clip.use_gelu", true),
        meta_bool("clip.use_silu", false),
        meta_u32("clip.vision.block_count", c.layers),
        meta_u32("clip.vision.embedding_length", c.width),
        meta_u32("clip.vision.attention.head_count", c.heads),
        meta_u32("clip.vision.feed_forward_length", c.mlp_width),
        meta_u32("clip.vision.projection_dim", c.projection),
        meta_u32("clip.vision.patch_size", c.patch),
        meta_u32("clip.vision.spatial_merge_size", c.merge),
        meta_f32("clip.vision.attention.layer_norm_epsilon", c.eps),
        meta_rgb("clip.vision.image_mean", c.mean),
        meta_rgb("clip.vision.image_std", c.stddev),
    };

    const std::uint64_t patch_half_bytes = W * 3U * PP * 2U;
    const std::uint64_t off_k0 = add_bytes(patch_half_bytes);
    const std::uint64_t off_k1 = add_bytes(patch_half_bytes);
    auto push_tensor = [&](std::string name, std::vector<std::uint64_t> dims, std::uint64_t off, std::uint64_t bytes) {
        gguf::TensorInfo t;
        t.name = std::move(name);
        t.dimensions = std::move(dims);
        t.ggml_type = 30U;  // BF16
        t.relative_offset = t.absolute_offset = off;
        t.byte_size = bytes;
        t.absolute_end = off + bytes;
        info.tensors.push_back(std::move(t));
    };
    push_tensor("v.patch_embd.weight", {c.patch, c.patch, 3U, W}, off_k0, patch_half_bytes);
    push_tensor("v.patch_embd.weight.1", {c.patch, c.patch, 3U, W}, off_k1, patch_half_bytes);

    std::vector<std::pair<std::uint64_t, std::uint64_t>> direct_spans;
    direct_spans.reserve(direct.size());
    for (const auto& entry : direct) {
        const auto* raw = lookup.find(entry.st_name);
        require(raw != nullptr, "missing tensor " + entry.st_name);
        const std::uint64_t bytes = raw->payload.range.bytes;
        const std::uint64_t off = add_bytes(bytes);
        direct_spans.emplace_back(off, bytes);
        push_tensor(entry.gguf_name, entry.gguf_dims, off, bytes);
    }
    info.data_offset = 0;
    info.file_size = total;
    (void)validate_vision(info);

    std::vector<std::byte> payload(static_cast<std::size_t>(total));
    // Split patch_embed [W, 3, 2, P, P] BF16 along temporal axis into k0 [W, 3, P, P] and k1 [W, 3, P, P].
    {
        const auto* raw = lookup.find(kPatchWeight);
        require(raw != nullptr && raw->payload.range.bytes == 2ULL * patch_half_bytes,
                "patch_embed.proj.weight byte size");
        std::vector<std::byte> patch_raw(static_cast<std::size_t>(raw->payload.range.bytes));
        if (const auto status = weight::read_slice(raw->payload, patch_raw); !status)
            bad("patch_embed.proj.weight: " + status.detail);
        const std::size_t frame_bytes = static_cast<std::size_t>(PP * 2U);
        std::byte* k0 = payload.data() + off_k0;
        std::byte* k1 = payload.data() + off_k1;
        for (std::uint64_t o = 0; o < W; ++o) {
            for (std::uint64_t ch = 0; ch < 3U; ++ch) {
                const std::size_t src = static_cast<std::size_t>(((o * 3U + ch) * 2U) * frame_bytes);
                const std::size_t dst = static_cast<std::size_t>((o * 3U + ch) * frame_bytes);
                std::memcpy(k0 + dst, patch_raw.data() + src, frame_bytes);
                std::memcpy(k1 + dst, patch_raw.data() + src + frame_bytes, frame_bytes);
            }
        }
    }
    for (std::size_t i = 0; i < direct.size(); ++i) {
        const auto* raw = lookup.find(direct[i].st_name);
        const auto [off, bytes] = direct_spans[i];
        auto dst = std::span<std::byte>(payload).subspan(static_cast<std::size_t>(off), static_cast<std::size_t>(bytes));
        if (const auto status = weight::read_slice(raw->payload, dst); !status)
            bad(direct[i].st_name + ": " + status.detail);
    }
    return vision::GgufWeights(std::move(info), std::move(payload));
}

}  // namespace

vision::GgufWeights load_qwen_vision_safetensors(const std::filesystem::path& path, const VisionConfig& expected) {
    std::shared_ptr<const weight::Source> source;
    if (const auto status = weight::open_source_path(path, source); !status)
        bad("cannot open " + path.string() + ": " + status.detail);
    return load_qwen_vision_safetensors_impl(std::move(source), expected);
}

vision::GgufWeights load_qwen_vision_safetensors(std::shared_ptr<const weight::Source> source,
                                                 const VisionConfig& expected) {
    return load_qwen_vision_safetensors_impl(std::move(source), expected);
}

std::string VisionRecipe::id() const {
    const auto bits = [](float v) { return std::bit_cast<std::uint32_t>(v); };
    const auto bits64 = [](double v) { return static_cast<unsigned long long>(std::bit_cast<std::uint64_t>(v)); };
    char text[160];
    std::snprintf(text, sizeof text, "%s%s-min%016llx-max%016llx-n%u-t%08x-a%08x-s1", filter_name(resampler.filter),
                  resampler.antialias ? "-aa" : "", bits64(min_pixels), bits64(max_pixels), max_tokens, bits(rope_theta),
                  bits(max_aspect));
    return text;
}

VisionAdapter::VisionAdapter(VisionConfig config, std::string weights_sha256_hex, LanguageBinding lm, VisionRecipe recipe)
    : config_(std::move(config)), sha_(std::move(weights_sha256_hex)), lm_(lm), recipe_(recipe) {
    if (sha_.size() != 64) bad("the weights digest must be 64 hex characters");
    if (config_.layers == 0 || config_.heads == 0 || config_.cell() == 0 || config_.pos_grid == 0 || config_.projection == 0)
        bad("incomplete configuration");
    require_vision_matches_language(config_, lm_);
    if (!std::isfinite(recipe_.rope_theta) || !(recipe_.rope_theta > 1.0F)) bad("recipe rope_theta");
    if (!std::isfinite(recipe_.min_pixels) || !std::isfinite(recipe_.max_pixels) || !(recipe_.min_pixels > 0.0) ||
        recipe_.max_pixels < recipe_.min_pixels)
        bad("recipe pixel bounds");
    if (recipe_.max_tokens == 0 || !(recipe_.max_aspect >= 1.0F)) bad("recipe token limit / aspect");
}

vision::EncoderConfig VisionAdapter::config() const {
    vision::EncoderConfig c;
    c.layers = config_.layers;
    c.width = config_.width;
    c.heads = config_.heads;
    c.mlp_width = config_.mlp_width;
    c.norm = vision::EncoderConfig::Norm::layernorm;
    c.eps = config_.eps;
    c.mlp = vision::EncoderConfig::Mlp::gelu_tanh;
    c.qkv_bias = c.out_bias = c.mlp_bias = c.patch_bias = true;
    c.pos = vision::EncoderConfig::Pos::rope2d_plus_learned;
    c.pos_grid = config_.pos_grid;
    c.rope_theta = recipe_.rope_theta;
    c.rope_pairing = vision::EncoderConfig::RopePairing::half;
    c.patch = config_.patch;
    c.temporal = 2;  // two patch kernels over the one frame of an image
    c.channels = 3;
    c.final_norm = true;  // the merger's LayerNorm acts on each patch row before the 2x2 merge
    return c;
}

std::string VisionAdapter::identity() const {
    return "qwen-vision/" + sha_ + "/t" + std::to_string(lm_.image_token) + "/h" + std::to_string(lm_.hidden) + "/" + recipe_.id();
}

vision::ResizeRule VisionAdapter::resize() const {
    vision::ResizeRule r;
    r.multiple = config_.cell();
    r.min_pixels = static_cast<std::uint64_t>(recipe_.min_pixels);
    r.max_pixels = static_cast<std::uint64_t>(recipe_.max_pixels);
    r.max_rows = recipe_.max_tokens;
    r.max_aspect = recipe_.max_aspect;
    return r;
}

bool VisionAdapter::device_resident_hidden() const { return vision::Encoder::project_packed_device(); }

unsigned VisionAdapter::max_encoder_rows() const {
    const std::uint64_t rows = std::uint64_t{recipe_.max_tokens} * config_.merge * config_.merge;
    return rows > 0x7FFFFFFFULL ? 0U : static_cast<unsigned>(rows);
}

vision::MergedGrid VisionAdapter::checked_grid(const vision::PatchGrid& grid) const {
    return vision::checked_merged_grid(grid, config_.merge, recipe_.max_tokens);
}

vision::Size VisionAdapter::target(int width, int height) const {
    if (width <= 0 || height <= 0) bad("empty image");
    if (static_cast<double>(std::max(width, height)) / static_cast<double>(std::min(width, height)) > recipe_.max_aspect)
        bad("the image aspect ratio exceeds " + std::to_string(recipe_.max_aspect));
    const vision::Size s = vision::smart_resize(height, width, static_cast<int>(config_.cell()), recipe_.min_pixels, recipe_.max_pixels);
    if (s.width <= 0 || s.height <= 0) bad("the image has no canvas");
    const std::uint64_t tokens = (static_cast<std::uint64_t>(s.height) / config_.cell()) * (static_cast<std::uint64_t>(s.width) / config_.cell());
    if (tokens > recipe_.max_tokens) bad("the image needs " + std::to_string(tokens) + " rows, the limit is " + std::to_string(recipe_.max_tokens));
    return s;
}

std::uint64_t VisionAdapter::rows_for_size(int width, int height) const {
    const vision::Size s = target(width, height);
    return (static_cast<std::uint64_t>(s.height) / config_.cell()) * (static_cast<std::uint64_t>(s.width) / config_.cell());
}

vision::PatchGrid VisionAdapter::patches(const vision::Image& image) const {
    if (image.width <= 0 || image.height <= 0 || image.rgb.size() != image.pixels() * 3U) bad("empty image");
    const vision::Size t = target(image.width, image.height);
    vision::check_grid_axes(static_cast<std::uint64_t>(t.height) / config_.patch, static_cast<std::uint64_t>(t.width) / config_.patch);
    vision::Image resized;
    const vision::Image* canvas = &image;
    if (t.width != image.width || t.height != image.height) {
        resized = vision::resize(image, t.width, t.height, recipe_.resampler);
        canvas = &resized;
    }
    const std::vector<float> pixels = vision::normalize_div255(*canvas, config_.mean, config_.stddev, false);
    const float* frame = pixels.data();
    vision::PatchSpec spec;
    spec.patch = static_cast<int>(config_.patch);
    spec.temporal = 2;
    spec.merge = static_cast<int>(config_.merge);  // rows in merge x merge block order, as the merger groups them
    vision::Patches p = vision::patchify(std::span<const float* const>(&frame, 1), canvas->height, canvas->width, spec);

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
    vision::validate(c);
    if (g.y.size() != g.rows || g.x.size() != g.rows || !g.grid_h || !g.grid_w) bad("patch coordinates");
    const unsigned G = c.pos_grid, W = c.width;
    if (!w.pos_embed || w.pos_embed.rows != std::size_t{G} * G || w.pos_embed.cols != W) bad("pos_embed");
    vision::PositionInputs p;

    // Learned table at linspace(0, G - 1, n) per axis.
    if (!w.pos_embed.data) throw std::logic_error("vision: tensor has no host payload");
    for (unsigned r = 0; r < g.rows; ++r)
        if (g.y[r] >= g.grid_h || g.x[r] >= g.grid_w) bad("patch coordinate outside the grid");
    p.addend.resize(std::size_t{g.rows} * W);
    std::vector<float> pos_f32;
    const float* pos_data = nullptr;
    if (w.pos_embed.type == vision::Tensor::Type::f32) {
        pos_data = static_cast<const float*>(w.pos_embed.data);
    } else if (std::size_t{g.rows} * 4U > w.pos_embed.rows) {
        pos_f32.resize(w.pos_embed.size());
        for (std::size_t i = 0; i < pos_f32.size(); ++i) pos_f32[i] = w.pos_embed.at(i);
        pos_data = pos_f32.data();
    }
    const float end = static_cast<float>(G - 1U);
    vision::layout::parallel_ranges(g.rows, std::size_t{W} * 4U, [&](std::size_t r0, std::size_t r1) {
        for (std::size_t r = r0; r < r1; ++r) {
            const float fy = linspace_at(g.y[r], g.grid_h, end), fx = linspace_at(g.x[r], g.grid_w, end);
            const auto y0 = static_cast<unsigned>(std::floor(fy)), x0 = static_cast<unsigned>(std::floor(fx));
            const unsigned y1 = std::min(static_cast<unsigned>(std::ceil(fy)), G - 1U), x1 = std::min(static_cast<unsigned>(std::ceil(fx)), G - 1U);
            const float dy = fy - static_cast<float>(y0), dx = fx - static_cast<float>(x0);
            const float wt[4] = {(1.0F - dy) * (1.0F - dx), (1.0F - dy) * dx, dy * (1.0F - dx), dy * dx};
            const std::size_t idx[4] = {std::size_t{y0} * G + x0, std::size_t{y0} * G + x1, std::size_t{y1} * G + x0, std::size_t{y1} * G + x1};
            float* const dst = p.addend.data() + r * W;
            if (pos_data) {
                const float* const p0 = pos_data + idx[0] * W;
                const float* const p1 = pos_data + idx[1] * W;
                const float* const p2 = pos_data + idx[2] * W;
                const float* const p3 = pos_data + idx[3] * W;
                for (unsigned k = 0; k < W; ++k) {
                    float acc = p0[k] * wt[0];
                    acc += p1[k] * wt[1];
                    acc += p2[k] * wt[2];
                    acc += p3[k] * wt[3];
                    dst[k] = acc;
                }
            } else {
                for (unsigned k = 0; k < W; ++k) {
                    float acc = w.pos_embed.at(idx[0] * W + k) * wt[0];
                    for (unsigned j = 1; j < 4U; ++j) acc += w.pos_embed.at(idx[j] * W + k) * wt[j];
                    dst[k] = acc;
                }
            }
        }
    });

    // Rotary: dim = head_dim / 2 angles per row, head_dim / 4 frequencies per axis.
    const unsigned half = c.head_dim() / 2U, nf = half / 2U;
    std::vector<float> inv(nf);
    for (unsigned f = 0; f < nf; ++f)
        inv[f] = 1.0F / std::pow(c.rope_theta, static_cast<float>(2U * f) / static_cast<float>(half));
    p.angles.resize(std::size_t{g.rows} * half);
    for (unsigned r = 0; r < g.rows; ++r)
        for (unsigned f = 0; f < nf; ++f) {
            p.angles[std::size_t{r} * half + f] = static_cast<float>(g.y[r]) * inv[f];
            p.angles[std::size_t{r} * half + nf + f] = static_cast<float>(g.x[r]) * inv[f];
        }
    return p;
}

void VisionAdapter::bind(vision::WeightSource& s, vision::EncoderWeights& w) {
    w = {};
    const std::size_t W = config_.width, M = config_.mlp_width, C = config_.merged_width(), P = config_.projection;
    const std::size_t pp = std::size_t{config_.patch} * config_.patch;
    {  // the two patch kernels as one [W][channel][frame][y][x] linear
        const vision::Tensor k0 = s.tensor("v.patch_embd.weight"), k1 = s.tensor("v.patch_embd.weight.1");
        expect_shape(k0, W, 3U * pp, "v.patch_embd.weight");
        expect_shape(k1, W, 3U * pp, "v.patch_embd.weight.1");
        auto& v = w.owned.emplace_back(W * 6U * pp, 0.0F);
        for (std::size_t o = 0; o < W; ++o)
            for (std::size_t c = 0; c < 3U; ++c)
                for (std::size_t k = 0; k < pp; ++k) {
                    v[((o * 3U + c) * 2U + 0U) * pp + k] = k0.at((o * 3U + c) * pp + k);
                    v[((o * 3U + c) * 2U + 1U) * pp + k] = k1.at((o * 3U + c) * pp + k);
                }
        w.patch_w = vision::Tensor{v.data(), vision::Tensor::Type::f32, W, 6U * pp};
    }
    w.patch_b = s.tensor("v.patch_embd.bias");
    w.pos_embed = s.tensor("v.position_embd.weight");
    expect_shape(w.pos_embed, std::size_t{config_.pos_grid} * config_.pos_grid, W, "v.position_embd.weight");
    w.final_norm_w = s.tensor("v.post_ln.weight");
    w.final_norm_b = s.tensor("v.post_ln.bias");
    w.blocks.resize(config_.layers);
    for (std::uint32_t l = 0; l < config_.layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        vision::BlockWeights& b = w.blocks[l];
        b.norm1_w = s.tensor(p + "ln1.weight");
        b.norm1_b = s.tensor(p + "ln1.bias");
        b.norm2_w = s.tensor(p + "ln2.weight");
        b.norm2_b = s.tensor(p + "ln2.bias");
        b.qkv_w = s.tensor(p + "attn_qkv.weight");
        b.qkv_b = s.tensor(p + "attn_qkv.bias");
        b.out_w = s.tensor(p + "attn_out.weight");
        b.out_b = s.tensor(p + "attn_out.bias");
        b.mlp1_w = s.tensor(p + "ffn_up.weight");
        b.mlp1_b = s.tensor(p + "ffn_up.bias");
        b.mlp2_w = s.tensor(p + "ffn_down.weight");
        b.mlp2_b = s.tensor(p + "ffn_down.bias");
        expect_shape(b.qkv_w, 3U * W, W, p + "attn_qkv.weight");
        expect_shape(b.mlp1_w, M, W, p + "ffn_up.weight");
        expect_shape(b.mlp2_w, W, M, p + "ffn_down.weight");
    }
    fc1_w_ = s.tensor("mm.0.weight");
    fc1_b_ = s.tensor("mm.0.bias");
    fc2_w_ = s.tensor("mm.2.weight");
    fc2_b_ = s.tensor("mm.2.bias");
    expect_shape(fc1_w_, C, C, "mm.0.weight");
    expect_shape(fc1_b_, C, 1, "mm.0.bias");
    expect_shape(fc2_w_, P, C, "mm.2.weight");
    expect_shape(fc2_b_, P, 1, "mm.2.bias");
}

std::vector<std::pair<vision::Tensor, vision::Tensor>> VisionAdapter::projector_linears() const {
    if (!fc1_w_) return {};
    return {{fc1_w_, fc1_b_}, {fc2_w_, fc2_b_}};
}

void VisionAdapter::project(vision::EncoderOutput& hidden, const vision::PatchGrid& grid, vision::DenseOps& dense,
                            vision::ProjectedRows& out) {
    const std::vector<float> rows = project_f32(hidden, grid, dense);
    out = {};
    out.rows = static_cast<unsigned>(rows.size() / config_.projection);
    out.width = config_.projection;
    out.bf16 = vision::to_bf16_rows(rows.data(), rows.size());
}

std::vector<float> VisionAdapter::project_f32(const vision::EncoderOutput& hidden, const vision::PatchGrid& grid,
                                              vision::DenseOps& dense) const {
    if (!fc1_w_) bad("project() before bind()");
    const vision::MergedGrid merged = checked_grid(grid);
    const unsigned m = config_.merge, cell = m * m;
    // The merger reads each cell as consecutive rows (slot-major feature slot * width + c): block order required.
    for (std::size_t r = 0; r < grid.y.size(); ++r) {
        const std::size_t block = r / cell, slot = r % cell;
        if (grid.y[r] != block / merged.grid_w * m + slot / m || grid.x[r] != block % merged.grid_w * m + slot % m)
            bad("the patch grid is not in merge-block order");
    }
    vision::MergeProjector projector;
    projector.ratio = m;
    projector.layout = vision::MergeProjector::Layout::packed_cells;
    projector.act = vision::Activation::gelu;
    projector.w1 = fc1_w_;
    projector.b1 = fc1_b_;
    projector.w2 = fc2_w_;
    projector.b2 = fc2_b_;
    std::vector<float> rows(std::size_t{merged.tokens} * config_.projection);
    dense.merge_project(hidden, grid.grid_h, grid.grid_w, projector, rows.data());
    for (const float v : rows)
        if (!std::isfinite(v)) throw std::runtime_error("qwen vision: non-finite image rows");
    return rows;
}

vision::SpanLayout VisionAdapter::layout(const vision::PatchGrid& grid) const {
    const vision::MergedGrid merged = checked_grid(grid);
    vision::SpanLayout s;
    s.grid_h = merged.grid_h;
    s.grid_w = merged.grid_w;
    s.real_token_id = lm_.image_token;
    s.role.assign(merged.tokens, vision::SpanLayout::Role::image);
    s.lm_pos.resize(merged.tokens);
    for (std::uint32_t i = 0; i < merged.tokens; ++i) s.lm_pos[i] = {0U, i / merged.grid_w, i % merged.grid_w};
    return s;
}

ExpandedPrompt expand_image_placeholders(const std::vector<std::uint32_t>& ids, std::uint32_t image_token,
                                         const std::vector<unsigned>& rows) {
    ExpandedPrompt out;
    std::size_t n = 0;
    for (const std::uint32_t id : ids) {
        if (id != image_token) {
            out.ids.push_back(id);
            continue;
        }
        if (n >= rows.size()) bad("more image placeholders than images");
        if (rows[n] == 0) bad("an image without rows");
        out.span_first.push_back(out.ids.size());
        out.ids.insert(out.ids.end(), rows[n], image_token);
        ++n;
    }
    if (n != rows.size()) bad("fewer image placeholders than images");
    return out;
}

}  // namespace strix::qwen_vision
