#include "strix/models/muse_glimmer/vision.hpp"

#include "strix/model_content_hash.hpp"
#include "strix/numeric/f16_bits.hpp"
#include "strix/serve/chat_template.hpp"
#ifdef MUSE_VISION_CUDA
#include "strix/vision/encoder_cuda.hpp"
#endif
#include "strix/weight/formats/packed_four.hpp"
#include "strix/weight/tensor_access.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::models::muse_glimmer {
namespace {

serve::Json read_json_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Muse vision: missing " + path.string());
    std::string text(std::istreambuf_iterator<char>{in}, {});
    return serve::parse_json(text);
}

const serve::Json& req_field(const serve::Json& obj, const char* key) {
    const auto* v = obj.find(key);
    if (!v) throw std::invalid_argument(std::string("Muse vision config: missing ") + key);
    return *v;
}

unsigned as_uint(const serve::Json& v, const char* name) {
    if (!v.is_number() || v.as_double() < 0.0 || std::floor(v.as_double()) != v.as_double())
        throw std::invalid_argument(std::string("Muse vision config: invalid ") + name);
    return static_cast<unsigned>(v.as_double());
}

float as_float(const serve::Json& v, const char* name) {
    if (!v.is_number() || !std::isfinite(v.as_double()))
        throw std::invalid_argument(std::string("Muse vision config: invalid ") + name);
    return static_cast<float>(v.as_double());
}

vision::Activation parse_act(std::string_view name) {
    if (name == "gelu") return vision::Activation::gelu;
    if (name == "gelu_pytorch_tanh" || name == "gelu_new") return vision::Activation::gelu_tanh;
    if (name == "silu") return vision::Activation::silu;
    throw std::invalid_argument("Muse vision config: unsupported activation " + std::string(name));
}

vision::Filter parse_pil_resample(unsigned code) {
    // PIL.Image.Resampling: NEAREST=0, LANCZOS=1, BILINEAR=2, BICUBIC=3
    switch (code) {
    case 1: return vision::Filter::lanczos;
    case 2: return vision::Filter::bilinear;
    case 3: return vision::Filter::bicubic;
    default: return vision::Filter::bilinear;
    }
}

float f8_e4m3_to_f32(std::uint8_t bits) noexcept {
    // IEEE-like OCP FP8 E4M3FN (1 sign, 4 exp bias 7, 3 mantissa, no inf, 0x7F/0xFF = NaN)
    const std::uint32_t sign = (bits >> 7U) & 1U;
    const std::uint32_t exp = (bits >> 3U) & 0xFU;
    const std::uint32_t mant = bits & 0x7U;
    if (exp == 0xFU && mant == 0x7U) return std::numeric_limits<float>::quiet_NaN();
    float v = 0.0F;
    if (exp == 0U) {
        v = std::ldexp(static_cast<float>(mant), -9);  // subnormal: mant * 2^-9
    } else {
        v = std::ldexp(1.0F + static_cast<float>(mant) * 0.125F, static_cast<int>(exp) - 7);
    }
    return sign ? -v : v;
}

float ue8m0_to_f32(std::uint8_t bits) noexcept {
    if (bits == 0xFFU) return std::numeric_limits<float>::quiet_NaN();
    if (bits == 0U) return std::ldexp(1.0F, -127);
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 23U);
}

// Read raw tensor bytes from an already-opened shard file given its Safetensors header metadata.
struct RawTensorInfo {
    std::string shard;
    std::string dtype;
    std::vector<std::size_t> shape;
    std::uint64_t begin = 0, end = 0;
};

struct ShardHandle {
    std::ifstream file;
    std::uint64_t data_offset = 0;
};

std::vector<std::uint8_t> read_raw(std::map<std::string, ShardHandle>& shards,
                                   const std::map<std::string, RawTensorInfo>& index,
                                   const std::string& name) {
    const auto it = index.find(name);
    if (it == index.end()) throw std::out_of_range("Muse vision: missing tensor " + name);
    const auto& info = it->second;
    auto& sh = shards.at(info.shard);
    const std::size_t nbytes = static_cast<std::size_t>(info.end - info.begin);
    std::vector<std::uint8_t> buf(nbytes);
    sh.file.seekg(static_cast<std::streamoff>(sh.data_offset + info.begin), std::ios::beg);
    if (!sh.file.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(nbytes)))
        throw std::runtime_error("Muse vision: short read for " + name);
    return buf;
}

std::vector<std::uint16_t> read_bf16_tensor(std::map<std::string, ShardHandle>& shards,
                                            const std::map<std::string, RawTensorInfo>& index,
                                            const std::string& name, std::size_t& rows, std::size_t& cols) {
    const auto& info = index.at(name);
    if (info.dtype != "BF16") throw std::runtime_error("Muse vision: expected BF16 for " + name + ", got " + info.dtype);
    rows = info.shape.empty() ? 1 : info.shape[0];
    cols = info.shape.size() >= 2 ? info.shape[1] : 1;
    const auto raw = read_raw(shards, index, name);
    std::vector<std::uint16_t> out(raw.size() / 2U);
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}

std::vector<std::uint16_t> load_linear_bf16(std::map<std::string, ShardHandle>& shards,
                                            const std::map<std::string, RawTensorInfo>& index,
                                            const std::string& base, std::size_t expect_rows, std::size_t expect_cols) {
    const std::string w_plain = base + ".weight";
    const std::string w_packed = base + ".weight_packed";
    const std::string w_scale = base + ".weight_scale";
    const std::string w_scale_inv = base + ".weight_scale_inv";
    const std::string w_scale_2 = base + ".weight_scale_2";
    const std::string w_min = base + ".weight_min";

    std::vector<std::uint16_t> out(expect_rows * expect_cols);

    if (index.contains(w_packed) && index.contains(w_min) && index.contains(w_scale)) {
        // INT4 affine (Q4_1-equivalent)
        const auto& pi = index.at(w_packed);
        const auto& si = index.at(w_scale);
        if (pi.shape.size() != 2 || pi.shape[0] != expect_rows || pi.shape[1] * 2 != expect_cols)
            throw std::runtime_error("Muse vision: bad INT4 shape for " + base);
        const std::size_t group_size = expect_cols / si.shape.at(1);
        const auto packed = read_raw(shards, index, w_packed);
        const auto scale = read_raw(shards, index, w_scale);
        const auto minv = read_raw(shards, index, w_min);
        dequant_int4_affine_bf16(packed.data(),
                                 reinterpret_cast<const std::uint16_t*>(scale.data()),
                                 reinterpret_cast<const std::uint16_t*>(minv.data()),
                                 expect_rows, expect_cols, group_size, out.data());
        return out;
    }

    if (index.contains(w_plain)) {
        const auto& wi = index.at(w_plain);
        if (wi.dtype == "BF16") {
            std::size_t r = 0, c = 0;
            auto v = read_bf16_tensor(shards, index, w_plain, r, c);
            if (r != expect_rows || c != expect_cols)
                throw std::runtime_error("Muse vision: bad BF16 shape for " + base);
            return v;
        }
        if (wi.dtype == "I8" && index.contains(w_scale)) {
            const auto& si = index.at(w_scale);
            if (wi.shape.size() != 2 || wi.shape[0] != expect_rows || wi.shape[1] != expect_cols)
                throw std::runtime_error("Muse vision: bad I8 shape for " + base);
            const std::size_t group_size = expect_cols / si.shape.at(1);
            const auto raw_w = read_raw(shards, index, w_plain);
            const auto scale = read_raw(shards, index, w_scale);
            dequant_int8_sym_bf16(reinterpret_cast<const std::int8_t*>(raw_w.data()),
                                  reinterpret_cast<const std::uint16_t*>(scale.data()),
                                  expect_rows, expect_cols, group_size, out.data());
            return out;
        }
        if (wi.dtype == "F8_E4M3" && index.contains(w_scale_inv)) {
            const auto& si = index.at(w_scale_inv);
            if (wi.shape.size() != 2 || wi.shape[0] != expect_rows || wi.shape[1] != expect_cols)
                throw std::runtime_error("Muse vision: bad FP8 shape for " + base);
            const std::size_t group_size = expect_cols / si.shape.at(1);
            const auto raw_w = read_raw(shards, index, w_plain);
            const auto scale_inv = read_raw(shards, index, w_scale_inv);
            dequant_fp8_e4m3_ue8m0_bf16(raw_w.data(), scale_inv.data(),
                                        expect_rows, expect_cols, group_size, out.data());
            return out;
        }
        if (wi.dtype == "U8" && index.contains(w_scale) && index.contains(w_scale_2)) {
            const auto& si = index.at(w_scale);
            if (wi.shape.size() != 2 || wi.shape[0] != expect_rows || wi.shape[1] * 2 != expect_cols)
                throw std::runtime_error("Muse vision: bad NVFP4 shape for " + base);
            const std::size_t group_size = expect_cols / si.shape.at(1);
            const auto packed = read_raw(shards, index, w_plain);
            const auto scale = read_raw(shards, index, w_scale);
            const auto scale_2 = read_raw(shards, index, w_scale_2);
            float s2 = 1.0F;
            if (scale_2.size() != 4U) throw std::runtime_error("Muse vision: bad weight_scale_2 size for " + base);
            std::memcpy(&s2, scale_2.data(), 4U);
            dequant_nvfp4_bf16(packed.data(), scale.data(), s2,
                               expect_rows, expect_cols, group_size, out.data());
            return out;
        }
    }
    throw std::runtime_error("Muse vision: unsupported or missing linear " + base);
}

std::map<std::string, std::string> read_weight_map(const std::filesystem::path& directory) {
    const auto idx_path = directory / "model.safetensors.index.json";
    std::map<std::string, std::string> map;
    if (!std::filesystem::is_regular_file(idx_path)) return map;
    const auto root = read_json_file(idx_path);
    const auto* wm = root.find("weight_map");
    if (!wm || !wm->is_object()) return map;
    for (const auto& [k, v] : wm->as_object()) {
        if (v.is_string()) map.emplace(k, v.as_string());
    }
    return map;
}

std::map<std::string, RawTensorInfo> parse_shard_headers(
    const std::filesystem::path& directory,
    const std::map<std::string, std::string>& weight_map,
    std::map<std::string, ShardHandle>& shards) {
    std::set<std::string> needed;
    for (const auto& [name, shard] : weight_map) {
        if (name.starts_with("model.vision_tower.") ||
            name.starts_with("model.vision_adapter.") ||
            name.starts_with("model.vision_projection.")) {
            needed.insert(shard);
        }
    }
    std::map<std::string, RawTensorInfo> out;
    for (const auto& shard_name : needed) {
        if (shard_name.find_first_of(":/\\") != std::string::npos ||
            std::filesystem::path(shard_name).extension() != ".safetensors")
            throw std::invalid_argument("Muse vision: invalid shard name " + shard_name);
        const auto path = directory / shard_name;
        ShardHandle sh;
        sh.file.open(path, std::ios::binary);
        if (!sh.file) throw std::runtime_error("Muse vision: cannot open " + path.string());
        std::uint64_t header_len = 0;
        if (!sh.file.read(reinterpret_cast<char*>(&header_len), 8) || header_len == 0 || header_len > (64ULL << 20U))
            throw std::runtime_error("Muse vision: invalid safetensors header in " + path.string());
        std::string header_str(static_cast<std::size_t>(header_len), '\0');
        if (!sh.file.read(header_str.data(), static_cast<std::streamsize>(header_len)))
            throw std::runtime_error("Muse vision: truncated safetensors header in " + path.string());
        sh.data_offset = 8ULL + header_len;
        const auto hdr = serve::parse_json(header_str);
        for (const auto& [k, v] : hdr.as_object()) {
            if (k == "__metadata__" || !v.is_object()) continue;
            if (!k.starts_with("model.vision_tower.") &&
                !k.starts_with("model.vision_adapter.") &&
                !k.starts_with("model.vision_projection.")) continue;
            RawTensorInfo info;
            info.shard = shard_name;
            info.dtype = req_field(v, "dtype").as_string();
            for (const auto& d : req_field(v, "shape").as_array())
                info.shape.push_back(static_cast<std::size_t>(d.as_double()));
            const auto& offs = req_field(v, "data_offsets").as_array();
            if (offs.size() != 2) throw std::runtime_error("Muse vision: bad data_offsets for " + k);
            info.begin = static_cast<std::uint64_t>(offs[0].as_double());
            info.end = static_cast<std::uint64_t>(offs[1].as_double());
            out.emplace(k, std::move(info));
        }
        shards.emplace(shard_name, std::move(sh));
    }
    return out;
}

std::string compute_vision_digest(const std::map<std::string, RawTensorInfo>& index,
                                  const MuseVisionConfig& cfg) {
    // Deterministic identity over vision config + tensor schema (avoids re-reading 1.6 GiB on startup).
    std::string material = "muse_glimmer_vision_v1|L=" + std::to_string(cfg.layers) +
                           "|W=" + std::to_string(cfg.width) +
                           "|H=" + std::to_string(cfg.heads) +
                           "|M=" + std::to_string(cfg.mlp_width) +
                           "|P=" + std::to_string(cfg.patch_size) +
                           "|T=" + std::to_string(cfg.patch_temporal) +
                           "|G=" + std::to_string(cfg.merge_size) +
                           "|IJ=" + std::to_string(cfg.use_ij_pos_encoding ? 1 : 0) +
                           "|N=" + std::to_string(index.size());
    for (const auto& [name, info] : index) {
        material += "|" + name + ":" + info.dtype + ":" + std::to_string(info.end - info.begin);
    }
    const auto sha = sha256_bytes_fast(std::span<const std::byte>(
        reinterpret_cast<const std::byte*>(material.data()), material.size()));
    return model_content_identity_hex(sha);
}

}  // namespace

std::optional<MuseVisionConfig> load_vision_config(const std::filesystem::path& directory) {
    const auto cfg_path = directory / "config.json";
    if (!std::filesystem::is_regular_file(cfg_path)) return std::nullopt;
    const auto root = read_json_file(cfg_path);
    const auto* vc = root.find("vision_config");
    if (!vc || !vc->is_object()) return std::nullopt;

    MuseVisionConfig out;
    out.layers = as_uint(req_field(*vc, "num_hidden_layers"), "num_hidden_layers");
    out.width = as_uint(req_field(*vc, "hidden_size"), "hidden_size");
    out.heads = as_uint(req_field(*vc, "num_attention_heads"), "num_attention_heads");
    out.mlp_width = as_uint(req_field(*vc, "intermediate_size"), "intermediate_size");
    out.eps = as_float(req_field(*vc, "layer_norm_eps"), "layer_norm_eps");
    out.patch_size = as_uint(req_field(*vc, "patch_size"), "patch_size");
    if (const auto* pt = vc->find("patch_temporal")) out.patch_temporal = as_uint(*pt, "patch_temporal");
    if (const auto* ms = vc->find("merge_size")) out.merge_size = as_uint(*ms, "merge_size");
    if (const auto* ph = vc->find("pos_emb_height")) out.pos_emb_height = as_uint(*ph, "pos_emb_height");
    if (const auto* pw = vc->find("pos_emb_width")) out.pos_emb_width = as_uint(*pw, "pos_emb_width");
    if (const auto* ij = vc->find("use_ij_pos_encoding")) out.use_ij_pos_encoding = ij->as_bool();
    if (const auto* rp = vc->find("rope_parameters"); rp && rp->is_object()) {
        if (const auto* rt = rp->find("rope_theta")) out.rope_theta = as_float(*rt, "rope_theta");
    }
    if (const auto* lt = vc->find("layer_types"); lt && lt->is_array()) {
        out.full_attention_layers.reserve(lt->as_array().size());
        for (const auto& entry : lt->as_array()) {
            const auto& s = entry.as_string();
            if (s == "full_attention") out.full_attention_layers.push_back(true);
            else if (s == "window_attention") out.full_attention_layers.push_back(false);
            else throw std::invalid_argument("Muse vision config: unknown layer_type " + s);
        }
        if (out.full_attention_layers.size() != out.layers)
            throw std::invalid_argument("Muse vision config: layer_types length mismatch");
    }
    if (const auto* phs = root.find("projector_hidden_size"))
        out.projector_hidden_size = as_uint(*phs, "projector_hidden_size");
    if (const auto* pa = root.find("projector_hidden_act"))
        out.projector_act = parse_act(pa->as_string());
    if (const auto* itid = root.find("image_token_id"))
        out.image_token_id = as_uint(*itid, "image_token_id");
    if (const auto* tc = root.find("text_config"); tc && tc->is_object()) {
        if (const auto* th = tc->find("hidden_size"))
            out.text_hidden_size = as_uint(*th, "hidden_size");
    }

    const auto proc_path = directory / "processor_config.json";
    if (std::filesystem::is_regular_file(proc_path)) {
        const auto proc = read_json_file(proc_path);
        if (const auto* ip = proc.find("image_processor"); ip && ip->is_object()) {
            if (const auto* m = ip->find("image_mean"); m && m->is_array() && m->as_array().size() == 3)
                for (unsigned c = 0; c < 3; ++c) out.image_mean[c] = as_float(m->as_array()[c], "image_mean");
            if (const auto* s = ip->find("image_std"); s && s->is_array() && s->as_array().size() == 3)
                for (unsigned c = 0; c < 3; ++c) out.image_std[c] = as_float(s->as_array()[c], "image_std");
            if (const auto* mit = ip->find("max_image_tokens"))
                out.max_image_tokens = as_uint(*mit, "max_image_tokens");
            if (const auto* rs = ip->find("resample"))
                out.resample = parse_pil_resample(as_uint(*rs, "resample"));
        }
    }
    return out;
}

bool has_vision_weights(const std::filesystem::path& directory) {
    const auto wm = read_weight_map(directory);
    return wm.contains("model.vision_projection.weight") &&
           wm.contains("model.vision_adapter.fc1.weight") &&
           wm.contains("model.vision_tower.patch_embedder.patch_embedding.weight");
}

void dequant_int4_affine_bf16(const std::uint8_t* packed, const std::uint16_t* scale_f16,
                              const std::uint16_t* min_f16, std::size_t rows, std::size_t cols,
                              std::size_t group_size, std::uint16_t* out_bf16) {
    using numeric::f16_bits::f16_bits_to_f32;
    if (cols % 2U != 0 || group_size == 0 || cols % group_size != 0)
        throw std::invalid_argument("Muse vision: invalid INT4 affine shape");
    const std::size_t groups = cols / group_size;
    const std::size_t packed_cols = cols / 2U;
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* pr = packed + r * packed_cols;
        const std::uint16_t* sr = scale_f16 + r * groups;
        const std::uint16_t* mr = min_f16 + r * groups;
        std::uint16_t* dst = out_bf16 + r * cols;
        for (std::size_t g = 0; g < groups; ++g) {
            const float s = f16_bits_to_f32(sr[g]);
            const float m = f16_bits_to_f32(mr[g]);
            const std::size_t c0 = g * group_size;
            for (std::size_t i = 0; i < group_size; i += 2U) {
                const std::uint8_t byte = pr[(c0 + i) / 2U];
                const float q0 = static_cast<float>(byte & 0x0FU);
                const float q1 = static_cast<float>(byte >> 4U);
                dst[c0 + i] = vision::to_bf16(q0 * s + m);
                dst[c0 + i + 1U] = vision::to_bf16(q1 * s + m);
            }
        }
    }
}

void dequant_int8_sym_bf16(const std::int8_t* weights, const std::uint16_t* scale_f16,
                           std::size_t rows, std::size_t cols, std::size_t group_size,
                           std::uint16_t* out_bf16) {
    using numeric::f16_bits::f16_bits_to_f32;
    if (group_size == 0 || cols % group_size != 0)
        throw std::invalid_argument("Muse vision: invalid INT8 symmetric shape");
    const std::size_t groups = cols / group_size;
    for (std::size_t r = 0; r < rows; ++r) {
        const std::int8_t* wr = weights + r * cols;
        const std::uint16_t* sr = scale_f16 + r * groups;
        std::uint16_t* dst = out_bf16 + r * cols;
        for (std::size_t g = 0; g < groups; ++g) {
            const float s = f16_bits_to_f32(sr[g]);
            const std::size_t c0 = g * group_size;
            for (std::size_t i = 0; i < group_size; ++i) {
                dst[c0 + i] = vision::to_bf16(static_cast<float>(wr[c0 + i]) * s);
            }
        }
    }
}

void dequant_fp8_e4m3_ue8m0_bf16(const std::uint8_t* weights_f8, const std::uint8_t* scale_inv_u8,
                                 std::size_t rows, std::size_t cols, std::size_t group_size,
                                 std::uint16_t* out_bf16) {
    if (group_size == 0 || cols % group_size != 0)
        throw std::invalid_argument("Muse vision: invalid FP8 E4M3 shape");
    const std::size_t groups = cols / group_size;
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* wr = weights_f8 + r * cols;
        const std::uint8_t* sr = scale_inv_u8 + r * groups;
        std::uint16_t* dst = out_bf16 + r * cols;
        for (std::size_t g = 0; g < groups; ++g) {
            const float s = ue8m0_to_f32(sr[g]);
            const std::size_t c0 = g * group_size;
            for (std::size_t i = 0; i < group_size; ++i) {
                dst[c0 + i] = vision::to_bf16(f8_e4m3_to_f32(wr[c0 + i]) * s);
            }
        }
    }
}

void dequant_nvfp4_bf16(const std::uint8_t* packed, const std::uint8_t* scale_f8, float scale_2,
                        std::size_t rows, std::size_t cols, std::size_t group_size,
                        std::uint16_t* out_bf16) {
    if (cols % 2U != 0 || group_size == 0 || cols % group_size != 0)
        throw std::invalid_argument("Muse vision: invalid NVFP4 shape");
    const std::size_t groups = cols / group_size;
    const std::size_t packed_cols = cols / 2U;
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* pr = packed + r * packed_cols;
        const std::uint8_t* sr = scale_f8 + r * groups;
        std::uint16_t* dst = out_bf16 + r * cols;
        for (std::size_t g = 0; g < groups; ++g) {
            const std::size_t c0 = g * group_size;
            const std::uint8_t sc = sr[g];
            for (std::size_t i = 0; i < group_size; i += 2U) {
                const std::uint8_t byte = pr[(c0 + i) / 2U];
                dst[c0 + i] = vision::to_bf16(weight::nvfp4_weight(byte & 0x0FU, sc, scale_2));
                dst[c0 + i + 1U] = vision::to_bf16(weight::nvfp4_weight(byte >> 4U, sc, scale_2));
            }
        }
    }
}

void muse_unshuffle_cells(const float* raster_hidden, unsigned grid_h, unsigned grid_w,
                          unsigned width, unsigned merge, float* out_merged) {
    const unsigned mh = grid_h / merge;
    const unsigned mw = grid_w / merge;
    const std::size_t cell = std::size_t{merge} * merge;
    const std::size_t out_dim = std::size_t{width} * cell;
    for (unsigned my = 0; my < mh; ++my) {
        for (unsigned mx = 0; mx < mw; ++mx) {
            float* dst = out_merged + (std::size_t{my} * mw + mx) * out_dim;
            for (unsigned dy = 0; dy < merge; ++dy) {
                for (unsigned dx = 0; dx < merge; ++dx) {
                    const std::size_t slot = std::size_t{dy} * merge + dx;
                    const float* src = raster_hidden + (std::size_t{my * merge + dy} * grid_w + (mx * merge + dx)) * width;
                    for (unsigned c = 0; c < width; ++c) {
                        dst[std::size_t{c} * cell + slot] = src[c];
                    }
                }
            }
        }
    }
}

void muse_window_to_raster(const float* src, unsigned rows, unsigned width,
                           std::span<const std::uint16_t> y, std::span<const std::uint16_t> x,
                           unsigned grid_h, unsigned grid_w, float* dst) {
    if (y.size() != rows || x.size() != rows || std::size_t{grid_h} * grid_w != rows)
        throw std::invalid_argument("Muse vision: window->raster geometry mismatch");
    for (unsigned r = 0; r < rows; ++r) {
        const std::size_t di = std::size_t{y[r]} * grid_w + x[r];
        std::memcpy(dst + di * width, src + std::size_t{r} * width, std::size_t{width} * sizeof(float));
    }
}

// ---- MuseVisionAdapter ----------------------------------------------------------------------

MuseVisionAdapter::MuseVisionAdapter(MuseVisionConfig cfg, std::string identity)
    : cfg_(std::move(cfg)), identity_(std::move(identity)) {
    if (cfg_.layers == 0 || cfg_.width == 0 || cfg_.heads == 0 || cfg_.width % cfg_.heads != 0)
        throw std::invalid_argument("Muse vision: invalid tower dimensions");
    if (cfg_.patch_size == 0 || cfg_.merge_size == 0 || cfg_.patch_temporal == 0)
        throw std::invalid_argument("Muse vision: invalid patch/merge geometry");
}

vision::EncoderConfig MuseVisionAdapter::config() const {
    vision::EncoderConfig c;
    c.layers = cfg_.layers;
    c.width = cfg_.width;
    c.heads = cfg_.heads;
    c.mlp_width = cfg_.mlp_width;
    c.norm = vision::EncoderConfig::Norm::layernorm;
    c.eps = cfg_.eps;
    c.mlp = vision::EncoderConfig::Mlp::gelu;
    c.qkv_bias = true;
    c.out_bias = true;
    c.mlp_bias = true;
    c.patch_bias = false;
    c.qk_norm = false;
    c.pos = vision::EncoderConfig::Pos::rope2d_plus_learned;
    c.rope_theta = cfg_.rope_theta;
    c.rope_pairing = vision::EncoderConfig::RopePairing::half;
    c.pos_grid = cfg_.pos_emb_height;
    c.patch = cfg_.patch_size;
    c.temporal = cfg_.patch_temporal;
    c.channels = 3;
    c.embed_norm = true;
    c.final_norm = true;
    c.full_attention_layers = cfg_.full_attention_layers;
    return c;
}

vision::ResizeRule MuseVisionAdapter::resize() const {
    const unsigned f = cfg_.factor();
    vision::ResizeRule r;
    r.multiple = f;
    r.min_pixels = std::uint64_t{f} * f;
    r.max_pixels = std::uint64_t{cfg_.max_image_tokens} * f * f;
    r.max_rows = cfg_.max_image_tokens;
    return r;
}

std::uint64_t MuseVisionAdapter::rows_for_size(int width, int height) const {
    if (width <= 0 || height <= 0) throw std::invalid_argument("Muse vision: invalid image dimensions");
    const unsigned f = cfg_.factor();
    const double min_px = static_cast<double>(std::uint64_t{f} * f);
    const double max_px = static_cast<double>(std::uint64_t{cfg_.max_image_tokens} * f * f);
    const vision::Size sz = vision::smart_resize(height, width, static_cast<int>(f), min_px, max_px);
    return static_cast<std::uint64_t>(sz.height / f) * static_cast<std::uint64_t>(sz.width / f);
}

vision::PatchGrid MuseVisionAdapter::patches(const vision::Image& image) const {
    const unsigned f = cfg_.factor();
    const unsigned p = cfg_.patch_size;
    const unsigned t_dim = cfg_.patch_temporal;
    const double min_px = static_cast<double>(std::uint64_t{f} * f);
    const double max_px = static_cast<double>(std::uint64_t{cfg_.max_image_tokens} * f * f);
    const vision::Size target = vision::smart_resize(image.height, image.width, static_cast<int>(f), min_px, max_px);
    const vision::Image resized = vision::resize(image, target.width, target.height, vision::Resampler{cfg_.resample, true});
    const std::vector<float> norm = vision::normalize(resized, cfg_.image_mean, cfg_.image_std);

    const unsigned gh = static_cast<unsigned>(target.height) / p;
    const unsigned gw = static_cast<unsigned>(target.width) / p;
    vision::check_grid_axes(gh, gw);
    const unsigned win = cfg_.window_patches();
    const bool windowed = cfg_.has_window_layers() && (gh > win || gw > win);
    const unsigned rows = gh * gw;
    const unsigned p2 = p * p;
    const unsigned frame_dim = 3U * p2;
    const unsigned pdim = t_dim * frame_dim;

    vision::PatchGrid g;
    g.rows = rows;
    g.patch_dim = pdim;
    g.grid_h = gh;
    g.grid_w = gw;
    g.data.resize(std::size_t{rows} * pdim);
    g.y.resize(rows);
    g.x.resize(rows);

    auto emit_patch = [&](unsigned out_r, unsigned py, unsigned px) {
        g.y[out_r] = static_cast<std::uint16_t>(py);
        g.x[out_r] = static_cast<std::uint16_t>(px);
        float* dst = g.data.data() + std::size_t{out_r} * pdim;
        // Weight layout verified from trained checkpoint: [O, T, C, ph, pw] (t_corr = 0.9714).
        for (unsigned c = 0; c < 3U; ++c) {
            for (unsigned dy = 0; dy < p; ++dy) {
                const std::size_t img_row = static_cast<std::size_t>(py * p + dy) * target.width;
                for (unsigned dx = 0; dx < p; ++dx) {
                    const float v = norm[(img_row + px * p + dx) * 3U + c];
                    const std::size_t off = std::size_t{c} * p2 + std::size_t{dy} * p + dx;
                    for (unsigned t = 0; t < t_dim; ++t) dst[std::size_t{t} * frame_dim + off] = v;
                }
            }
        }
    };

    if (!windowed) {
        unsigned out_r = 0;
        for (unsigned py = 0; py < gh; ++py)
            for (unsigned px = 0; px < gw; ++px)
                emit_patch(out_r++, py, px);
    } else {
        unsigned out_r = 0;
        for (unsigned wy = 0; wy < gh; wy += win) {
            const unsigned y_end = std::min(wy + win, gh);
            for (unsigned wx = 0; wx < gw; wx += win) {
                const unsigned x_end = std::min(wx + win, gw);
                for (unsigned py = wy; py < y_end; ++py)
                    for (unsigned px = wx; px < x_end; ++px)
                        emit_patch(out_r++, py, px);
                g.tile_end.push_back(out_r);
            }
        }
    }
    return g;
}

void MuseVisionAdapter::bind(vision::WeightSource& source, vision::EncoderWeights& w) {
    w.blocks.clear();
    w.blocks.resize(cfg_.layers);
    w.patch_w = source.tensor("model.vision_tower.patch_embedder.patch_embedding.weight");
    w.pos_embed = source.tensor("model.vision_tower.patch_embedder.position_embedding_table.weight");
    w.embed_norm_w = source.tensor("model.vision_tower.ln_pre.weight");
    w.embed_norm_b = source.tensor("model.vision_tower.ln_pre.bias");
    w.final_norm_w = source.tensor("model.vision_tower.ln_post.weight");
    w.final_norm_b = source.tensor("model.vision_tower.ln_post.bias");
    for (unsigned l = 0; l < cfg_.layers; ++l) {
        const std::string pfx = "model.vision_tower.layers." + std::to_string(l) + ".";
        auto& b = w.blocks[l];
        b.norm1_w = source.tensor(pfx + "norm1.weight");
        b.norm1_b = source.tensor(pfx + "norm1.bias");
        b.qkv_w = source.tensor(pfx + "attn.qkv.weight");
        b.qkv_b = source.tensor(pfx + "attn.qkv.bias");
        b.out_w = source.tensor(pfx + "attn.proj.weight");
        b.out_b = source.tensor(pfx + "attn.proj.bias");
        b.norm2_w = source.tensor(pfx + "norm2.weight");
        b.norm2_b = source.tensor(pfx + "norm2.bias");
        b.mlp1_w = source.tensor(pfx + "mlp.fc1.weight");
        b.mlp1_b = source.tensor(pfx + "mlp.fc1.bias");
        b.mlp2_w = source.tensor(pfx + "mlp.fc2.weight");
        b.mlp2_b = source.tensor(pfx + "mlp.fc2.bias");
    }
    fc1_w_ = source.tensor("model.vision_adapter.fc1.weight");
    fc2_w_ = source.tensor("model.vision_adapter.fc2.weight");
    proj_w_ = source.tensor("model.vision_projection.weight");
}

vision::PositionInputs MuseVisionAdapter::positions(const vision::EncoderConfig& c,
                                                    const vision::EncoderWeights& w,
                                                    const vision::PatchGrid& g) const {
    vision::PositionInputs p;
    const unsigned W = c.width;
    const unsigned th = cfg_.pos_emb_height;
    const unsigned tw = cfg_.pos_emb_width;
    p.addend.resize(std::size_t{g.rows} * W);

    // Bilinear interpolation of the learned [th, tw, W] position embedding table.
    // With use_ij_pos_encoding=true, coordinate (y, x) maps to row i=y, col j=x (standard row-major).
    for (unsigned r = 0; r < g.rows; ++r) {
        const unsigned py = g.y.empty() ? (r / g.grid_w) : g.y[r];
        const unsigned px = g.x.empty() ? (r % g.grid_w) : g.x[r];
        const float fy = (g.grid_h > 1 && th > 1)
            ? static_cast<float>(py) * static_cast<float>(th - 1U) / static_cast<float>(g.grid_h - 1U)
            : 0.0F;
        const float fx = (g.grid_w > 1 && tw > 1)
            ? static_cast<float>(px) * static_cast<float>(tw - 1U) / static_cast<float>(g.grid_w - 1U)
            : 0.0F;
        const unsigned y0 = std::min(static_cast<unsigned>(std::floor(fy)), th - 1U);
        const unsigned x0 = std::min(static_cast<unsigned>(std::floor(fx)), tw - 1U);
        const unsigned y1 = std::min(y0 + 1U, th - 1U);
        const unsigned x1 = std::min(x0 + 1U, tw - 1U);
        const float wy = fy - static_cast<float>(y0);
        const float wx = fx - static_cast<float>(x0);
        const float w00 = (1.0F - wy) * (1.0F - wx);
        const float w01 = (1.0F - wy) * wx;
        const float w10 = wy * (1.0F - wx);
        const float w11 = wy * wx;
        const std::size_t i00 = std::size_t{y0} * tw + x0;
        const std::size_t i01 = std::size_t{y0} * tw + x1;
        const std::size_t i10 = std::size_t{y1} * tw + x0;
        const std::size_t i11 = std::size_t{y1} * tw + x1;
        float* dst = p.addend.data() + std::size_t{r} * W;
        for (unsigned k = 0; k < W; ++k) {
            dst[k] = w.pos_embed.at(i00 * W + k) * w00 +
                     w.pos_embed.at(i01 * W + k) * w01 +
                     w.pos_embed.at(i10 * W + k) * w10 +
                     w.pos_embed.at(i11 * W + k) * w11;
        }
    }

    // 2D axial RoPE angles in FP32: MuseGlimmer uses [W, H] order (x in [0..nf), y in [nf..half)).
    const unsigned half = c.head_dim() / 2U;
    const unsigned nf = half / 2U;
    std::vector<float> inv(nf);
    for (unsigned f = 0; f < nf; ++f) {
        inv[f] = 1.0F / static_cast<float>(
            std::pow(static_cast<double>(c.rope_theta),
                     static_cast<double>(static_cast<float>(2U * f) / static_cast<float>(half))));
    }
    p.angles.resize(std::size_t{g.rows} * half);
    for (unsigned r = 0; r < g.rows; ++r) {
        const unsigned py = g.y.empty() ? (r / g.grid_w) : g.y[r];
        const unsigned px = g.x.empty() ? (r % g.grid_w) : g.x[r];
        for (unsigned f = 0; f < nf; ++f) {
            p.angles[std::size_t{r} * half + f] = static_cast<float>(px) * inv[f];
            p.angles[std::size_t{r} * half + nf + f] = static_cast<float>(py) * inv[f];
        }
    }
    return p;
}

void MuseVisionAdapter::project(vision::EncoderOutput& hidden, const vision::PatchGrid& grid,
                                vision::DenseOps& dense, vision::ProjectedRows& out) {
    const auto mg = vision::checked_merged_grid(grid, cfg_.merge_size, cfg_.max_image_tokens, false);
    if (hidden.rows != grid.rows || hidden.width != cfg_.width || hidden.hidden.size() != std::size_t{grid.rows} * cfg_.width)
        throw std::invalid_argument("Muse vision: hidden shape mismatch");

    // Reorder window-tiled rows back to raster (grid_h, grid_w) if tiled.
    const float* raster = hidden.hidden.data();
    std::vector<float> raster_buf;
    if (!grid.tile_end.empty()) {
        raster_buf.resize(hidden.hidden.size());
        muse_window_to_raster(hidden.hidden.data(), grid.rows, cfg_.width, grid.y, grid.x,
                              grid.grid_h, grid.grid_w, raster_buf.data());
        raster = raster_buf.data();
    }

    // Channel-first 2x2 pixel-unshuffle -> [tokens][width * 4].
    const std::size_t tokens = mg.tokens;
    const std::size_t merged_dim = std::size_t{cfg_.width} * cfg_.merge_size * cfg_.merge_size;
    std::vector<float> merged(tokens * merged_dim);
    muse_unshuffle_cells(raster, grid.grid_h, grid.grid_w, cfg_.width, cfg_.merge_size, merged.data());

    // vision_adapter.fc1 -> act -> vision_adapter.fc2 -> vision_projection
    const std::size_t h_proj = cfg_.projector_hidden_size;
    const std::size_t h_lm = cfg_.text_hidden_size;
    std::vector<float> mid(tokens * h_proj);
    dense.linear(fc1_w_, {}, merged.data(), tokens, mid.data());
    for (float& v : mid) v = vision::activate(cfg_.projector_act, v);

    std::vector<float> adapted(tokens * fc2_w_.rows);
    dense.linear(fc2_w_, {}, mid.data(), tokens, adapted.data());

    std::vector<float> lm_rows(tokens * h_lm);
    dense.linear(proj_w_, {}, adapted.data(), tokens, lm_rows.data());

    out.rows = mg.tokens;
    out.width = cfg_.text_hidden_size;
    out.bf16 = vision::to_bf16_rows(lm_rows.data(), lm_rows.size());
    out.deep.clear();
}

vision::SpanLayout MuseVisionAdapter::layout(const vision::PatchGrid& grid) const {
    const auto mg = vision::checked_merged_grid(grid, cfg_.merge_size, cfg_.max_image_tokens, false);
    vision::SpanLayout l;
    l.role.assign(mg.tokens, vision::SpanLayout::Role::image);
    l.lm_pos.reserve(mg.tokens);
    for (unsigned r = 0; r < mg.tokens; ++r) l.lm_pos.push_back({r, 0U, 0U});
    l.real_token_id = cfg_.image_token_id;
    l.grid_h = mg.grid_h;
    l.grid_w = mg.grid_w;
    return l;
}

std::vector<std::pair<vision::Tensor, vision::Tensor>> MuseVisionAdapter::projector_linears() const {
    if (!fc1_w_ || !fc2_w_ || !proj_w_) return {};
    return {{fc1_w_, {}}, {fc2_w_, {}}, {proj_w_, {}}};
}

unsigned MuseVisionAdapter::max_encoder_rows() const {
    return cfg_.max_image_tokens * cfg_.merge_size * cfg_.merge_size;
}

// ---- MuseVisionWeights ----------------------------------------------------------------------

void MuseVisionWeights::load_from_checkpoint(const std::filesystem::path& directory, const MuseVisionConfig& cfg) {
    const auto wm = read_weight_map(directory);
    std::map<std::string, ShardHandle> shards;
    const auto index = parse_shard_headers(directory, wm, shards);
    if (index.empty()) throw std::runtime_error("Muse vision: no vision tensors found in " + directory.string());

    std::map<std::string, Entry, std::less<>> next;
    auto put_bf16 = [&](const std::string& name) {
        std::size_t r = 0, c = 0;
        auto v = read_bf16_tensor(shards, index, name, r, c);
        next.emplace(name, Entry{std::move(v), r, c});
    };

    const unsigned W = cfg.width;
    const unsigned M = cfg.mlp_width;
    const unsigned pdim = 3U * cfg.patch_temporal * cfg.patch_size * cfg.patch_size;

    // Non-layer tensors
    put_bf16("model.vision_tower.patch_embedder.patch_embedding.weight");
    put_bf16("model.vision_tower.patch_embedder.position_embedding_table.weight");
    put_bf16("model.vision_tower.ln_pre.weight");
    put_bf16("model.vision_tower.ln_pre.bias");
    put_bf16("model.vision_tower.ln_post.weight");
    put_bf16("model.vision_tower.ln_post.bias");
    put_bf16("model.vision_adapter.fc1.weight");
    put_bf16("model.vision_adapter.fc2.weight");
    put_bf16("model.vision_projection.weight");

    if (next.at("model.vision_tower.patch_embedder.patch_embedding.weight").cols != pdim)
        throw std::runtime_error("Muse vision: patch_embedding shape mismatch");

    // 50 transformer blocks: dequantize and fuse q,k,v -> qkv
    for (unsigned l = 0; l < cfg.layers; ++l) {
        const std::string pfx = "model.vision_tower.layers." + std::to_string(l) + ".";
        put_bf16(pfx + "norm1.weight");
        put_bf16(pfx + "norm1.bias");
        put_bf16(pfx + "norm2.weight");
        put_bf16(pfx + "norm2.bias");

        auto qw = load_linear_bf16(shards, index, pfx + "attn.q_proj", W, W);
        auto kw = load_linear_bf16(shards, index, pfx + "attn.k_proj", W, W);
        auto vw = load_linear_bf16(shards, index, pfx + "attn.v_proj", W, W);
        std::vector<std::uint16_t> qkv_w;
        qkv_w.reserve(qw.size() + kw.size() + vw.size());
        qkv_w.insert(qkv_w.end(), qw.begin(), qw.end());
        qkv_w.insert(qkv_w.end(), kw.begin(), kw.end());
        qkv_w.insert(qkv_w.end(), vw.begin(), vw.end());
        next.emplace(pfx + "attn.qkv.weight", Entry{std::move(qkv_w), 3U * W, W});

        std::size_t br = 0, bc = 0;
        auto qb = read_bf16_tensor(shards, index, pfx + "attn.q_proj.bias", br, bc);
        auto kb = read_bf16_tensor(shards, index, pfx + "attn.k_proj.bias", br, bc);
        auto vb = read_bf16_tensor(shards, index, pfx + "attn.v_proj.bias", br, bc);
        std::vector<std::uint16_t> qkv_b;
        qkv_b.reserve(qb.size() + kb.size() + vb.size());
        qkv_b.insert(qkv_b.end(), qb.begin(), qb.end());
        qkv_b.insert(qkv_b.end(), kb.begin(), kb.end());
        qkv_b.insert(qkv_b.end(), vb.begin(), vb.end());
        next.emplace(pfx + "attn.qkv.bias", Entry{std::move(qkv_b), 3U * W, 1});

        auto ow = load_linear_bf16(shards, index, pfx + "attn.proj", W, W);
        next.emplace(pfx + "attn.proj.weight", Entry{std::move(ow), W, W});
        put_bf16(pfx + "attn.proj.bias");

        auto f1w = load_linear_bf16(shards, index, pfx + "mlp.fc1", M, W);
        next.emplace(pfx + "mlp.fc1.weight", Entry{std::move(f1w), M, W});
        put_bf16(pfx + "mlp.fc1.bias");

        auto f2w = load_linear_bf16(shards, index, pfx + "mlp.fc2", W, M);
        next.emplace(pfx + "mlp.fc2.weight", Entry{std::move(f2w), W, M});
        put_bf16(pfx + "mlp.fc2.bias");
    }

    digest_ = compute_vision_digest(index, cfg);
    tensors_ = std::move(next);
    loaded_ = true;
}

void MuseVisionWeights::clear() {
    tensors_.clear();
    loaded_ = false;
}

void MuseVisionWeights::clear_bulk_keep_pos_embed() {
    for (auto it = tensors_.begin(); it != tensors_.end();) {
        if (it->first == "model.vision_tower.patch_embedder.position_embedding_table.weight") ++it;
        else it = tensors_.erase(it);
    }
}

bool MuseVisionWeights::has(std::string_view name) const {
    return tensors_.contains(name);
}

vision::Tensor MuseVisionWeights::tensor(std::string_view name) {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::out_of_range("Muse vision: missing bound tensor " + std::string(name));
    const auto& e = it->second;
    return vision::Tensor{e.bf16.data(), vision::Tensor::Type::bf16, e.rows, e.cols, e.bf16.data()};
}

// ---- MuseVisionStack ------------------------------------------------------------------------

std::unique_ptr<MuseVisionStack> make_muse_vision_stack(
    const std::filesystem::path& directory,
    bool use_cuda,
    const serve::media::Limits& limits) {
    auto cfg = load_vision_config(directory);
    if (!cfg || !has_vision_weights(directory)) return nullptr;

    // Fast header-only identity for ApiMediaBridge construction (zero shard payload read on startup!).
    const auto wm = read_weight_map(directory);
    std::map<std::string, ShardHandle> shards;
    const auto index = parse_shard_headers(directory, wm, shards);
    const std::string digest = compute_vision_digest(index, *cfg);
    shards.clear();

    auto st = std::make_unique<MuseVisionStack>();
    st->cfg = *cfg;
    st->directory = directory;
    st->adapter = std::make_unique<MuseVisionAdapter>(st->cfg, digest);

    const vision::EncoderConfig enc_cfg = st->adapter->config();
#ifdef MUSE_VISION_CUDA
    const bool cuda_active = use_cuda;
#else
    const bool cuda_active = false;
#endif
#ifdef MUSE_VISION_HIP
    const bool hip_active = use_cuda && vision::hip_supported(enc_cfg);
#else
    const bool hip_active = false;
#endif
#ifdef MUSE_VISION_CUDA
    if (cuda_active) {
        vision::CudaEncoderOptions opt;
        opt.tensor_cores = true;
        st->encoder = std::make_unique<vision::CudaEncoder>(enc_cfg, opt);
    } else
#endif
#ifdef MUSE_VISION_HIP
    if (hip_active) {
        st->encoder = std::make_unique<vision::Encoder>(enc_cfg);
    } else
#endif
    {
        (void)use_cuda;
        st->encoder = std::make_unique<vision::ReferenceEncoder>(enc_cfg, st->weights);
    }
    st->cache = std::make_unique<vision::EmbedCache>(vision::EmbedCache::budget_from_env());

    vision::ApiMediaOptions mo;
    mo.placeholder = "<|patch|>";
    mo.max_rows = st->cfg.max_image_tokens;
    mo.lm_width = st->cfg.text_hidden_size;
    mo.axes = 1;
    mo.limits.max_bytes = limits.max_image_bytes;
    mo.limits.max_pixels = limits.max_pixels;

    MuseVisionStack* raw = st.get();
    mo.on_first_encode = [raw, cuda_active, hip_active] {
        std::cerr << "Muse vision: loading vision tower from " << raw->directory.string() << "...\n";
        raw->source.load_from_checkpoint(raw->directory, raw->cfg);
        raw->adapter->bind(raw->source, raw->weights);
#ifdef MUSE_VISION_CUDA
        if (cuda_active) {
            auto& cuda = static_cast<vision::CudaEncoder&>(*raw->encoder);
            cuda.load(raw->weights);
            for (const auto& [w, b] : raw->adapter->projector_linears()) cuda.prepare_linear(w, b);
            std::cerr << "Muse vision: loaded CUDA tower ("
                      << (cuda.device_bytes() / (1024.0 * 1024.0)) << " MiB VRAM)\n";
            // Release bulk CPU BF16 copies after GPU upload (keep 3 MiB pos_embed for positions()).
            raw->source.clear_bulk_keep_pos_embed();
        }
#endif
#ifdef MUSE_VISION_HIP
        if (hip_active) {
            auto& hip = static_cast<vision::Encoder&>(*raw->encoder);
            hip.load(raw->weights);
            for (const auto& [w, b] : raw->adapter->projector_linears()) hip.prepare_linear(w, b);
            std::cerr << "Muse vision: loaded HIP tower ("
                      << (hip.device_bytes() / (1024.0 * 1024.0)) << " MiB VRAM)\n";
            // Release bulk CPU BF16 copies after GPU upload (keep 3 MiB pos_embed for positions()).
            raw->source.clear_bulk_keep_pos_embed();
        }
#endif
        (void)cuda_active;
        (void)hip_active;
    };
    mo.on_first_encode_failure = [raw, cuda_active, hip_active] {
        raw->source.clear();
#ifdef MUSE_VISION_CUDA
        if (cuda_active) static_cast<vision::CudaEncoder&>(*raw->encoder).unload();
#endif
#ifdef MUSE_VISION_HIP
        if (hip_active) static_cast<vision::Encoder&>(*raw->encoder).unload();
#endif
        (void)cuda_active;
        (void)hip_active;
    };

    st->bridge = std::make_shared<vision::ApiMediaBridge>(
        *st->adapter, *st->encoder, st->weights, st->cache.get(), st->interner, std::move(mo));
    return st;
}

}  // namespace strix::models::muse_glimmer
