#include "strix/hy4/tensor_source.hpp"

#include "strix/gguf_reader.hpp"
#include "strix/q8_0_rule.hpp"
#include "strix/serve/json.hpp"
#include "strix/weight/compressed_tensors.hpp"
#include "strix/weight/confined_file.hpp"
#include "strix/weight/formats/fp8_block.hpp"
#include "strix/weight/formats/ieee_half.hpp"
#include "strix/weight/formats/int4_g128.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include "strix/weight/hy4_hf_map.hpp"
#include "strix/weight/pack_source.hpp"
#include "strix/weight/shard_name.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strix::hy4 {
namespace {

namespace w = strix::weight;
namespace g128 = strix::weight::int4_g128;
namespace sf = strix::weight::scalar_float;
namespace hf = strix::weight::hy4_hf;

constexpr std::uint32_t kGgmlF32 = 0U;
constexpr std::uint32_t kGgmlQ8_0 = 8U;
constexpr std::uint32_t kGgmlBf16 = 30U;

constexpr std::size_t kLinearChunkRows = 128U;       // Aligned to FP8 128x128 block height
constexpr std::size_t kRawStreamChunkBytes = 4U << 20U;
constexpr std::size_t kMaxConfigBytes = 16U << 20U;
constexpr std::size_t kMaxConfigValues = 65536U;

std::string blk(std::uint32_t layer, std::string_view tail) {
    return "blk." + std::to_string(layer) + "." + std::string(tail);
}

std::uint64_t q8_row_bytes(std::uint64_t width) {
    if (width == 0U || width % q8_0::group_values != 0U) {
        throw std::invalid_argument("hy4 tensor_source: Q8_0 width must be a positive multiple of 32");
    }
    return (width / q8_0::group_values) * q8_0::block_bytes;
}

void quantize_f32_rows_to_q8_0(const float* src, std::size_t rows, std::size_t cols, std::uint8_t* dst) {
    const std::size_t blocks_per_row = cols / q8_0::group_values;
    std::uint8_t* out = dst;
    for (std::size_t r = 0; r < rows; ++r) {
        const float* row = src + r * cols;
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            const auto grp = q8_0::quantize_group(row + b * q8_0::group_values);
            std::uint16_t d_f16 = 0U;
            if (!w::ieee_half::encode_finite(grp.d, d_f16)) {
                throw std::runtime_error("hy4 tensor_source: Q8_0 block scale overflowed FP16");
            }
            out[0] = static_cast<std::uint8_t>(d_f16 & 0xFFU);
            out[1] = static_cast<std::uint8_t>(d_f16 >> 8U);
            std::memcpy(out + 2U, grp.q, q8_0::group_values);
            out += q8_0::block_bytes;
        }
    }
}

g128::ScaleDtype parse_wire_float_dtype(std::string_view dtype) {
    if (dtype == "F32") return g128::ScaleDtype::f32;
    if (dtype == "BF16") return g128::ScaleDtype::bf16;
    if (dtype == "F16") return g128::ScaleDtype::f16;
    return g128::ScaleDtype::none;
}

void decode_float_bytes_to_f32(std::span<const std::uint8_t> raw, g128::ScaleDtype dtype, std::span<float> out) {
    const std::size_t elem = g128::scale_dtype_bytes(dtype);
    if (elem == 0U || raw.size() != out.size() * elem) {
        throw std::runtime_error("hy4 tensor_source: float decode size mismatch");
    }
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = g128::decode_scale(raw.data() + i * elem, dtype);
    }
}

void read_slice_exact(const w::Slice& slice, std::span<std::uint8_t> out, std::string_view what) {
    if (slice.range.bytes != out.size()) {
        throw std::runtime_error("hy4 tensor_source: byte size mismatch reading " + std::string(what));
    }
    const auto st = w::read_slice(slice, std::as_writable_bytes(out));
    if (!st) {
        throw std::runtime_error("hy4 tensor_source: read failed for " + std::string(what) + ": " + st.detail);
    }
}

std::vector<float> read_raw_tensor_f32(const w::RawTensor& raw) {
    const auto dtype = parse_wire_float_dtype(raw.wire_dtype);
    const std::size_t elem = g128::scale_dtype_bytes(dtype);
    if (elem == 0U || raw.payload.range.bytes % elem != 0U) {
        throw std::runtime_error("hy4 tensor_source: expected float tensor for " + raw.name + " (got " + raw.wire_dtype + ")");
    }
    const std::size_t count = static_cast<std::size_t>(raw.payload.range.bytes / elem);
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(raw.payload.range.bytes));
    read_slice_exact(raw.payload, buf, raw.name);
    std::vector<float> out(count);
    decode_float_bytes_to_f32(buf, dtype, out);
    return out;
}

// ---- Exact portable NumPy SeedSequence + PCG64 (XSL-RR-128/64) + Lemire bounded uint64 ----
struct U128 {
    std::uint64_t hi = 0;
    std::uint64_t lo = 0;
};

U128 u128_add(U128 a, U128 b) noexcept {
    const std::uint64_t lo = a.lo + b.lo;
    const std::uint64_t carry = lo < a.lo ? 1ULL : 0ULL;
    return {a.hi + b.hi + carry, lo};
}

U128 u64_mul_wide(std::uint64_t a, std::uint64_t b) noexcept {
    const std::uint64_t a_lo = a & 0xFFFF'FFFFULL;
    const std::uint64_t a_hi = a >> 32U;
    const std::uint64_t b_lo = b & 0xFFFF'FFFFULL;
    const std::uint64_t b_hi = b >> 32U;
    const std::uint64_t p0 = a_lo * b_lo;
    const std::uint64_t p1 = a_lo * b_hi;
    const std::uint64_t p2 = a_hi * b_lo;
    const std::uint64_t p3 = a_hi * b_hi;
    const std::uint64_t mid1 = (p0 >> 32U) + (p1 & 0xFFFF'FFFFULL) + (p2 & 0xFFFF'FFFFULL);
    const std::uint64_t lo = (p0 & 0xFFFF'FFFFULL) | (mid1 << 32U);
    const std::uint64_t hi = p3 + (p1 >> 32U) + (p2 >> 32U) + (mid1 >> 32U);
    return {hi, lo};
}

U128 u128_mul(U128 a, U128 b) noexcept {
    U128 r = u64_mul_wide(a.lo, b.lo);
    r.hi += a.hi * b.lo + a.lo * b.hi;
    return r;
}

std::array<std::uint64_t, 4> numpy_seed_sequence_u64(std::uint64_t seed) noexcept {
    constexpr std::uint32_t kInitA = 0x43b0d7e5U;
    constexpr std::uint32_t kMultA = 0x931e8875U;
    constexpr std::uint32_t kInitB = 0x8b51f9ddU;
    constexpr std::uint32_t kMultB = 0x58f38dedU;
    constexpr std::uint32_t kMixMultL = 0xca01f9ddU;
    constexpr std::uint32_t kMixMultR = 0x4973f715U;
    constexpr unsigned kXShift = 16U;

    std::uint32_t hash_const = kInitA;
    const auto hashmix = [&](std::uint32_t value) noexcept -> std::uint32_t {
        value ^= hash_const;
        hash_const *= kMultA;
        value *= hash_const;
        value ^= value >> kXShift;
        return value;
    };
    const auto mix = [](std::uint32_t x, std::uint32_t y) noexcept -> std::uint32_t {
        std::uint32_t result = kMixMultL * x - kMixMultR * y;
        result ^= result >> kXShift;
        return result;
    };

    std::array<std::uint32_t, 2> entropy{};
    std::size_t entropy_len = 1U;
    entropy[0] = static_cast<std::uint32_t>(seed & 0xFFFF'FFFFULL);
    if ((seed >> 32U) != 0ULL) {
        entropy[1] = static_cast<std::uint32_t>(seed >> 32U);
        entropy_len = 2U;
    }

    std::array<std::uint32_t, 4> pool{};
    for (std::size_t i = 0; i < pool.size(); ++i) {
        pool[i] = hashmix(i < entropy_len ? entropy[i] : 0U);
    }
    for (std::size_t i = 0; i < pool.size(); ++i) {
        for (std::size_t j = 0; j < pool.size(); ++j) {
            if (i != j) pool[j] = mix(pool[j], hashmix(pool[i]));
        }
    }

    std::uint32_t out_const = kInitB;
    std::array<std::uint32_t, 8> words{};
    for (std::size_t i = 0; i < words.size(); ++i) {
        std::uint32_t v = pool[i % pool.size()] ^ out_const;
        out_const *= kMultB;
        v *= out_const;
        v ^= v >> kXShift;
        words[i] = v;
    }

    std::array<std::uint64_t, 4> out{};
    for (std::size_t i = 0; i < 4U; ++i) {
        out[i] = static_cast<std::uint64_t>(words[2U * i]) | (static_cast<std::uint64_t>(words[2U * i + 1U]) << 32U);
    }
    return out;
}

class NumpyPcg64 {
public:
    explicit NumpyPcg64(std::uint64_t seed) noexcept {
        const auto s = numpy_seed_sequence_u64(seed);
        const U128 initstate{s[0], s[1]};
        const U128 initseq{s[2], s[3]};
        // inc = (initseq << 1) | 1
        inc_ = {(initseq.hi << 1U) | (initseq.lo >> 63U), (initseq.lo << 1U) | 1ULL};
        state_ = {0ULL, 0ULL};
        step();
        state_ = u128_add(state_, initstate);
        step();
    }

    std::uint64_t next_u64() noexcept {
        step();
        const std::uint64_t x = state_.hi ^ state_.lo;
        const unsigned rot = static_cast<unsigned>(state_.hi >> 58U);
        return std::rotr(x, static_cast<int>(rot));
    }

    // Lemire bounded uint64 in [0, bound) matching NumPy random_bounded_uint64(off=0, rng=bound-1).
    std::uint64_t bounded(std::uint64_t bound) noexcept {
        if (bound <= 1ULL) return 0ULL;
        const std::uint64_t rng = bound;  // exclusive upper bound (NumPy rng + 1)
        U128 m = u64_mul_wide(next_u64(), rng);
        if (m.lo < rng) {
            const std::uint64_t t = (0ULL - rng) % rng;
            while (m.lo < t) {
                m = u64_mul_wide(next_u64(), rng);
            }
        }
        return m.hi;
    }

private:
    void step() noexcept {
        constexpr U128 kMult{2549297995355413924ULL, 4865540595714422341ULL};
        state_ = u128_add(u128_mul(state_, kMult), inc_);
    }

    U128 state_{};
    U128 inc_{};
};

// ---- HF Config parsing (config.json + lookup_table tensor) ----
std::string read_text_file(const std::filesystem::path& path, const char* what) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(std::string(what) + ": cannot open " + path.string());
    std::string text;
    char buf[1 << 16];
    for (;;) {
        in.read(buf, sizeof buf);
        const auto n = static_cast<std::size_t>(in.gcount());
        if (n > kMaxConfigBytes - text.size()) {
            throw std::runtime_error(std::string(what) + ": exceeds size limit: " + path.string());
        }
        text.append(buf, n);
        if (!in) break;
    }
    if (!in.eof()) throw std::runtime_error(std::string(what) + ": read error on " + path.string());
    return text;
}

bool json_u32(const serve::Json& obj, const char* key, std::uint32_t& out) {
    const auto* v = obj.find(key);
    if (!v || !v->is_number()) return false;
    const auto i = v->as_int();
    if (i < 0 || i > 0x7FFFFFFFLL) return false;
    out = static_cast<std::uint32_t>(i);
    return true;
}

bool json_u64(const serve::Json& obj, const char* key, std::uint64_t& out) {
    const auto* v = obj.find(key);
    if (!v || !v->is_number()) return false;
    const auto i = v->as_int();
    if (i < 0) return false;
    out = static_cast<std::uint64_t>(i);
    return true;
}

bool json_f32(const serve::Json& obj, const char* key, float& out) {
    const auto* v = obj.find(key);
    if (!v || !v->is_number()) return false;
    out = static_cast<float>(v->as_double());
    return true;
}

std::filesystem::path resolve_checkpoint_dir(const std::filesystem::path& p) {
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::is_directory(p, ec)
        ? p
        : (p.has_parent_path() && !p.parent_path().empty() ? p.parent_path() : std::filesystem::path("."));
    auto s = dir.string();
    while (s.size() > 1U && (s.back() == '/' || s.back() == '\\')) s.pop_back();
    return std::filesystem::path(std::move(s));
}

Config parse_hf_config_with_checkpoint(const std::filesystem::path& checkpoint_dir,
                                       const w::PackCheckpoint& checkpoint,
                                       hf::Hy4HfModelConfig& hf_cfg_out,
                                       std::string& lm_prefix_out) {
    const auto config_path = checkpoint_dir / "config.json";
    const auto config_text = read_text_file(config_path, "hy4 config.json");
    if (const auto st = hf::parse_hy4_hf_config(config_text, hf_cfg_out); !st) {
        throw std::invalid_argument(config_path.string() + ": " + st.detail);
    }

    const auto root = serve::parse_json_unique(config_text, kMaxConfigBytes, kMaxConfigValues);
    if (!root.is_object()) throw std::invalid_argument(config_path.string() + ": expected JSON object");
    const auto* tc_ptr = root.find("text_config");
    const serve::Json& tc = (tc_ptr && tc_ptr->is_object()) ? *tc_ptr : root;

    Config c;
    c.hidden = hf_cfg_out.hidden_size;
    c.vocab = hf_cfg_out.vocab_size;
    c.layers = hf_cfg_out.num_hidden_layers;
    (void)json_f32(tc, "rms_norm_eps", c.rms_eps);
    (void)json_f32(tc, "hc_eps", c.hc_eps);
    c.q_lora = hf_cfg_out.q_lora_rank;
    c.kv_lora = hf_cfg_out.kv_lora_rank;
    c.qk_nope = hf_cfg_out.qk_nope_head_dim;
    c.qk_rope = hf_cfg_out.qk_rope_head_dim;
    c.v_head = hf_cfg_out.v_head_dim;

    if (const auto* rp = tc.find("rope_parameters"); rp && rp->is_object()) {
        if (const auto* dsa = rp->find("deepseek_sparse_attention"); dsa && dsa->is_object()) {
            (void)json_f32(*dsa, "rope_theta", c.rope_theta_indexed);
        }
        if (const auto* swa = rp->find("sliding_attention"); swa && swa->is_object()) {
            (void)json_f32(*swa, "rope_theta", c.rope_theta_sliding);
        }
    } else {
        (void)json_f32(tc, "rope_theta", c.rope_theta_indexed);
        (void)json_f32(tc, "swa_rope_theta", c.rope_theta_sliding);
    }
    (void)json_u32(tc, "sliding_window", c.window);
    c.index_heads = hf_cfg_out.index_n_heads;
    c.index_dim = hf_cfg_out.index_head_dim;
    c.index_ratio = hf_cfg_out.index_compress_ratio;
    if (!json_u32(tc, "compressed_indexer_group_topk", c.index_groups)) {
        std::uint32_t topk = 2048U;
        if (json_u32(tc, "index_topk", topk) && c.index_ratio > 0U) c.index_groups = topk / c.index_ratio;
    }

    c.experts = hf_cfg_out.n_routed_experts;
    (void)json_u32(tc, "num_experts_per_tok", c.top_k);
    c.latent = hf_cfg_out.routed_expert_hidden_size;
    c.expert_ff = hf_cfg_out.moe_intermediate_size;
    c.shared_ff = hf_cfg_out.moe_intermediate_size * hf_cfg_out.n_shared_experts;
    c.dense_ff = hf_cfg_out.intermediate_size;
    (void)json_f32(tc, "routed_scaling_factor", c.routed_scale);
    (void)json_f32(tc, "swiglu_limit", c.swiglu_limit);

    c.indexed.resize(c.layers);
    c.heads.resize(c.layers);
    c.dense.resize(c.layers);
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        c.indexed[l] = hf_cfg_out.is_dsa_at(l) ? 1U : 0U;
        c.heads[l] = hf_cfg_out.heads_at(l);
        c.dense[l] = hf_cfg_out.is_dense_at(l) ? 1U : 0U;
    }

    // PackTensorSource::build_catalog() does not yet catalog HF NextN (blk.{c.layers}.*) weights.
    // Clamp c.nextn = 0 until HF NextN layer cataloging is implemented so Forward and serving do
    // not advertise or attempt to load an uncataloged MTP block on bundled-NextN HF checkpoints.
    std::uint32_t nextn = 0U;
    if (json_u32(tc, "num_nextn_predict_layers", nextn) && nextn > 0U) {
        std::fprintf(stderr,
                     "hy4 pack source: config.json reports num_nextn_predict_layers=%u, "
                     "clamping to 0 until HF NextN layer cataloging is implemented\n",
                     nextn);
    }
    c.nextn = 0U;

    // Detect optional "language_model." tensor prefix.
    lm_prefix_out.clear();
    if (checkpoint.find("language_model.model.embed_tokens.weight") != nullptr) {
        lm_prefix_out = "language_model.";
    }

    // Engram geometry + lookup_table + deterministic multipliers.
    c.engram_layers = hf_cfg_out.engram_layers;
    std::sort(c.engram_layers.begin(), c.engram_layers.end());
    c.ngram = hf_cfg_out.engram_max_ngram_size;
    c.heads_per_ngram = hf_cfg_out.engram_n_head_per_ngram;
    c.engram_dim = hf_cfg_out.engram_head_dim();
    if (!json_u32(tc, "engram_pad_id", c.pad_token)) {
        (void)json_u32(tc, "pad_token_id", c.pad_token);
    }

    std::uint64_t engram_seed = 0ULL;
    (void)json_u64(tc, "engram_seed", engram_seed);

    if (!c.engram_layers.empty()) {
        const auto* ev = tc.find("engram_layer_head_vocab_sizes");
        if (!ev || !ev->is_object()) {
            throw std::invalid_argument(config_path.string() + ": missing engram_layer_head_vocab_sizes");
        }
        std::uint64_t running_offset = 0ULL;
        const std::uint32_t expected_orders = c.ngram > 1U ? c.ngram - 1U : 0U;
        for (const std::uint32_t layer0 : c.engram_layers) {
            const std::string key = std::to_string(layer0 + 1U);
            const auto* layer_arr = ev->find(key);
            if (!layer_arr || !layer_arr->is_array() || layer_arr->as_array().size() != expected_orders) {
                throw std::invalid_argument(config_path.string() + ": invalid engram_layer_head_vocab_sizes for layer " + key);
            }
            for (const auto& ngram_arr : layer_arr->as_array()) {
                if (!ngram_arr.is_array() || ngram_arr.as_array().size() != c.heads_per_ngram) {
                    throw std::invalid_argument(config_path.string() + ": invalid engram head count for layer " + key);
                }
                for (const auto& sz : ngram_arr.as_array()) {
                    const auto n = sz.as_int();
                    if (n <= 0) throw std::invalid_argument(config_path.string() + ": non-positive engram modulus");
                    c.head_offsets.push_back(running_offset);
                    c.head_sizes.push_back(static_cast<std::uint64_t>(n));
                    running_offset += static_cast<std::uint64_t>(n);
                }
            }
        }

        // Read compressed token map from the first Engram layer's lookup_table tensor (I32).
        const std::string lt_name = lm_prefix_out + "model.layers." + std::to_string(c.engram_layers.front()) +
                                    ".engram_layer.lookup_table";
        const auto* lt_raw = checkpoint.find(lt_name);
        if (!lt_raw || lt_raw->wire_dtype != "I32" || lt_raw->extents.size() != 1U || lt_raw->extents[0] == 0U) {
            throw std::runtime_error("hy4 pack source: missing or invalid I32 lookup_table tensor: " + lt_name);
        }
        const std::size_t lt_len = static_cast<std::size_t>(lt_raw->extents[0]);
        std::vector<std::uint8_t> lt_bytes(lt_len * 4U);
        read_slice_exact(lt_raw->payload, lt_bytes, lt_name);
        c.token_map.resize(lt_len);
        std::int32_t max_compressed = -1;
        for (std::size_t i = 0; i < lt_len; ++i) {
            const std::uint32_t u = g128::read_u32_le(lt_bytes.data() + i * 4U);
            const std::int32_t v = static_cast<std::int32_t>(u);
            if (v < 0) throw std::runtime_error("hy4 pack source: negative entry in " + lt_name);
            c.token_map[i] = v;
            if (v > max_compressed) max_compressed = v;
        }
        c.engram_table_size = static_cast<std::uint32_t>(lt_len);
        const std::uint64_t compressed_vocab = static_cast<std::uint64_t>(max_compressed) + 1ULL;
        c.engram_mult = compute_hy4_engram_multipliers(engram_seed, c.engram_layers, c.ngram, compressed_vocab);
    } else {
        // Config::validate() requires a non-empty token_map even when engram_layers is empty.
        c.token_map.assign(std::max<std::uint32_t>(1U, c.vocab), 0);
        c.engram_table_size = static_cast<std::uint32_t>(c.token_map.size());
    }

    c.validate();
    return c;
}

// ---- GGUF TensorSource implementation ----
class GgufTensorSource final : public TensorSource {
public:
    explicit GgufTensorSource(std::span<const std::filesystem::path> parts)
        : parts_(parts.begin(), parts.end()) {
        if (parts_.empty()) throw std::invalid_argument("hy4 gguf source: no GGUF parts provided");
        config_ = Config::from_gguf(parts_.front());

        for (std::size_t pi = 0; pi < parts_.size(); ++pi) {
            const auto info = gguf::read_file(parts_[pi]);
            for (const auto& ti : info.tensors) {
                if (ti.name == "per_layer_token_embd.weight") {
                    if (ti.dimensions.size() < 2U) {
                        throw std::runtime_error("hy4 gguf source: per_layer_token_embd.weight rank < 2");
                    }
                    const auto elem = static_cast<std::uint32_t>(ti.dimensions[0]);
                    const auto rows = ti.dimensions[1];
                    engram_.tables.push_back(engram::Table{ti.absolute_offset, rows, parts_[pi]});
                    engram_.row_format = engram::RowFormat{elem, engram::RowScale::none};
                    continue;
                }
                if (index_.count(ti.name) != 0U) {
                    throw std::runtime_error("hy4 gguf source: duplicate tensor across parts: " + ti.name);
                }
                const std::size_t idx = tensors_.size();
                index_.emplace(ti.name, idx);
                TensorEncoding enc = TensorEncoding::ggml_raw;
                if (ti.ggml_type == kGgmlF32) enc = TensorEncoding::f32;
                else if (ti.ggml_type == kGgmlBf16) enc = TensorEncoding::bf16;
                else if (ti.ggml_type == kGgmlQ8_0) enc = TensorEncoding::q8_0;
                tensors_.push_back(TensorDesc{
                    ti.name,
                    enc,
                    ti.ggml_type,
                    ti.dimensions,
                    ti.byte_size,
                    false,
                });
                locations_.push_back(GgufTensorLocation{pi, parts_[pi], ti.absolute_offset, ti.byte_size});
            }
        }
    }

    TensorSourceKind kind() const noexcept override { return TensorSourceKind::gguf; }
    const Config& config() const noexcept override { return config_; }
    std::span<const TensorDesc> tensors() const noexcept override { return tensors_; }
    const TensorDesc* find(std::string_view name) const noexcept override {
        const auto it = index_.find(std::string(name));
        return it == index_.end() ? nullptr : &tensors_[it->second];
    }
    const EngramTablesDesc& engram_tables() const noexcept override { return engram_; }
    std::string identity_tag() const override { return {}; }
    std::span<const std::filesystem::path> part_paths() const noexcept override { return parts_; }

    std::optional<GgufTensorLocation> gguf_location(std::string_view name) const override {
        const auto it = index_.find(std::string(name));
        if (it == index_.end()) return std::nullopt;
        return locations_[it->second];
    }

    void stream_tensor(std::string_view name, const TensorChunkSink& sink) const override {
        const auto it = index_.find(std::string(name));
        if (it == index_.end()) throw std::out_of_range("hy4 gguf source: tensor not found: " + std::string(name));
        const auto& loc = locations_[it->second];
        std::ifstream in(loc.part_path, std::ios::binary);
        if (!in) throw std::runtime_error("hy4 gguf source: cannot open " + loc.part_path.string());
        in.seekg(static_cast<std::streamoff>(loc.absolute_offset), std::ios::beg);
        if (!in) throw std::runtime_error("hy4 gguf source: seek failed for " + std::string(name));

        std::vector<std::uint8_t> buf(static_cast<std::size_t>(std::min<std::uint64_t>(loc.byte_size, kRawStreamChunkBytes)));
        std::uint64_t done = 0U;
        while (done < loc.byte_size) {
            const std::size_t take = static_cast<std::size_t>(std::min<std::uint64_t>(buf.size(), loc.byte_size - done));
            in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(take));
            if (static_cast<std::size_t>(in.gcount()) != take) {
                throw std::runtime_error("hy4 gguf source: short read for " + std::string(name));
            }
            sink(done, std::span<const std::uint8_t>(buf.data(), take));
            done += take;
        }
    }

private:
    std::vector<std::filesystem::path> parts_;
    Config config_;
    std::vector<TensorDesc> tensors_;
    std::vector<GgufTensorLocation> locations_;
    std::unordered_map<std::string, std::size_t> index_;
    EngramTablesDesc engram_;
};

// ---- PackCheckpoint TensorSource implementation ----
class PackTensorSource final : public TensorSource {
public:
    explicit PackTensorSource(const std::filesystem::path& checkpoint_path)
        : root_paths_{resolve_checkpoint_dir(checkpoint_path)},
          checkpoint_dir_(root_paths_.front()) {
        if (const auto st = w::PackCheckpoint::open(checkpoint_path.string(), checkpoint_); !st) {
            throw std::runtime_error("hy4 pack source: cannot open checkpoint " + checkpoint_path.string() + ": " + st.detail);
        }
        config_ = parse_hf_config_with_checkpoint(checkpoint_dir_, checkpoint_, hf_config_, lm_prefix_);
        build_catalog();
    }

    TensorSourceKind kind() const noexcept override { return TensorSourceKind::pack_checkpoint; }
    const Config& config() const noexcept override { return config_; }
    std::span<const TensorDesc> tensors() const noexcept override { return tensors_; }
    const TensorDesc* find(std::string_view name) const noexcept override {
        const auto it = index_.find(std::string(name));
        return it == index_.end() ? nullptr : &tensors_[it->second];
    }
    const EngramTablesDesc& engram_tables() const noexcept override { return engram_; }
    std::string identity_tag() const override {
        return has_lossy_transcode_ ? "pack-int4-g128+q8_0-linears-v1" : "pack-native-v1";
    }
    std::span<const std::filesystem::path> part_paths() const noexcept override { return root_paths_; }
    std::optional<GgufTensorLocation> gguf_location(std::string_view) const override { return std::nullopt; }

    void stream_tensor(std::string_view name, const TensorChunkSink& sink) const override {
        const auto it = index_.find(std::string(name));
        if (it == index_.end()) throw std::out_of_range("hy4 pack source: tensor not found: " + std::string(name));
        const auto& rec = records_[it->second];
        switch (rec.op) {
        case Op::direct_f32: stream_direct_f32(rec, sink); return;
        case Op::direct_bf16: stream_direct_bf16(rec, sink); return;
        case Op::linear_to_q8: stream_linear_q8(rec, sink); return;
        case Op::kv_b_k_transpose_q8: stream_kv_b_k_q8(rec, sink); return;
        case Op::kv_b_v_slice_q8: stream_kv_b_v_q8(rec, sink); return;
        case Op::experts_int4_g128: stream_experts_int4_g128(rec, sink); return;
        case Op::engram_kv_concat_q8: stream_engram_kv_q8(rec, sink); return;
        case Op::engram_kv_bias_concat_f32: stream_engram_kv_bias_f32(rec, sink); return;
        case Op::engram_gate_fold_f32: stream_engram_gate_fold_f32(rec, sink); return;
        case Op::engram_stack_f32: stream_engram_stack_f32(rec, sink); return;
        }
        throw std::logic_error("hy4 pack source: unknown tensor op");
    }

private:
    enum class Op : std::uint8_t {
        direct_f32,
        direct_bf16,
        linear_to_q8,
        kv_b_k_transpose_q8,
        kv_b_v_slice_q8,
        experts_int4_g128,
        engram_kv_concat_q8,
        engram_kv_bias_concat_f32,
        engram_gate_fold_f32,
        engram_stack_f32,
    };

    enum class ExpertPart : std::uint8_t { gate, up, down };

    struct Record {
        Op op = Op::direct_f32;
        std::string hf_name;           // Primary HF tensor or module name
        std::string aux_name;          // Auxiliary prefix (e.g. experts prefix or layer prefix)
        std::uint32_t layer = 0;
        std::uint64_t rows = 0;        // Logical rows (or per-expert rows)
        std::uint64_t cols = 0;        // Logical cols (input width)
        std::uint64_t heads = 0;       // Attention heads (for kv_b) or expert count
        ExpertPart expert_part = ExpertPart::gate;
        bool expert_fused_bank = false;
        bool is_fp8 = false;
        std::vector<std::string> sources;       // For concat / stack
        std::vector<std::uint8_t> source_is_fp8;  // Per-source FP8 128x128 flag for engram_kv_concat_q8
        std::vector<std::string> fold_partner;  // For norm_query when folding engram_gate
    };

    const w::RawTensor& require_raw(const std::string& hf_name) const {
        const auto* raw = checkpoint_.find(hf_name);
        if (!raw) throw std::runtime_error("hy4 pack source: missing HF tensor: " + hf_name);
        return *raw;
    }

    void require_float_raw(const std::string& hf_name, std::uint64_t expected_elems) const {
        const auto& raw = require_raw(hf_name);
        const auto dtype = parse_wire_float_dtype(raw.wire_dtype);
        if (dtype == g128::ScaleDtype::none) {
            throw std::runtime_error("hy4 pack source: expected float tensor for " + hf_name + " (got " + raw.wire_dtype + ")");
        }
        if (raw.payload.range.bytes != expected_elems * g128::scale_dtype_bytes(dtype)) {
            throw std::runtime_error("hy4 pack source: byte size mismatch for " + hf_name);
        }
    }

    w::CompressedFp8MatrixView bind_fp8_matrix(const std::string& full_module_name,
                                               std::uint64_t rows,
                                               std::uint64_t cols) const {
        w::CompressedFp8MatrixView view;
        if (hf_config_.has_quantization_config) {
            if (const auto st = w::bind_compressed_fp8_matrix(hf_config_.quant_config, checkpoint_, full_module_name,
                                                              rows, cols, view);
                !st) {
                throw std::runtime_error("hy4 pack source: FP8 bind failed for " + full_module_name + ": " + st.detail);
            }
            return view;
        }
        const std::string weight_name = full_module_name + ".weight";
        w::PackMatrixSource pms;
        if (const auto st = w::PackMatrixSource::bind(checkpoint_, require_raw(weight_name), pms); !st) {
            throw std::runtime_error("hy4 pack source: FP8 bind failed for " + weight_name + ": " + st.detail);
        }
        if (pms.encoding != w::PackMatrixSource::Encoding::fp8_block || pms.rows != rows || pms.columns != cols) {
            throw std::runtime_error("hy4 pack source: FP8 shape/encoding mismatch for " + weight_name);
        }
        view.rows = pms.rows;
        view.cols = pms.columns;
        view.codes = pms.codes;
        view.scales = pms.scales;
        view.scale_dtype = pms.scale_dtype == g128::ScaleDtype::none ? g128::ScaleDtype::f32 : pms.scale_dtype;
        view.weight_name = weight_name;
        return view;
    }

    std::vector<float> read_fp8_scales_f32(const w::CompressedFp8MatrixView& view, const std::string& label) const {
        const std::size_t s_elem = g128::scale_dtype_bytes(view.scale_dtype);
        const std::size_t scale_rows = (view.rows + 127U) / 128U;
        const std::size_t scale_cols = (view.cols + 127U) / 128U;
        if (s_elem == 0U || view.scales.range.bytes != std::uint64_t{scale_rows} * scale_cols * s_elem) {
            throw std::runtime_error("hy4 pack source: invalid FP8 block scale tensor for " + label);
        }
        std::vector<std::uint8_t> raw_scales(static_cast<std::size_t>(view.scales.range.bytes));
        read_slice_exact(view.scales, raw_scales, view.scale_name.empty() ? label : view.scale_name);
        std::vector<float> scales_f32(scale_rows * scale_cols);
        for (std::size_t i = 0; i < scales_f32.size(); ++i) {
            const float sv = g128::decode_scale(raw_scales.data() + i * s_elem, view.scale_dtype);
            if (!g128::is_finite_f32(sv)) {
                throw std::runtime_error("hy4 pack source: non-finite FP8 block scale in " + label);
            }
            scales_f32[i] = sv;
        }
        return scales_f32;
    }

    bool validate_linear_matrix(const std::string& full_module_name, std::uint64_t rows, std::uint64_t cols) const {
        const std::string weight_name = full_module_name + ".weight";
        const auto& raw = require_raw(weight_name);
        const bool is_fp8 = (raw.wire_dtype == "F8_E4M3" || raw.wire_dtype == "F8_E4M3FN");
        if (is_fp8) {
            (void)bind_fp8_matrix(full_module_name, rows, cols);
            return true;
        }
        const auto dtype = parse_wire_float_dtype(raw.wire_dtype);
        if (dtype == g128::ScaleDtype::none) {
            throw std::runtime_error("hy4 pack source: unsupported linear dtype " + raw.wire_dtype + " for " + weight_name);
        }
        if (raw.payload.range.bytes != rows * cols * g128::scale_dtype_bytes(dtype)) {
            throw std::runtime_error("hy4 pack source: byte size mismatch for " + weight_name);
        }
        return false;
    }

    std::string hf_path(std::string_view tail) const {
        return lm_prefix_ + std::string(tail);
    }

    std::string layer_prefix(std::uint32_t l) const {
        return lm_prefix_ + "model.layers." + std::to_string(l) + ".";
    }

    void add_entry(TensorDesc desc, Record rec) {
        if (desc.lossy_transcode) has_lossy_transcode_ = true;
        const std::size_t idx = tensors_.size();
        index_.emplace(desc.name, idx);
        tensors_.push_back(std::move(desc));
        records_.push_back(std::move(rec));
    }

    void add_direct_f32(std::string canonical, std::string hf_name, std::vector<std::uint64_t> gguf_dims) {
        const auto& raw = require_raw(hf_name);
        const auto dtype = parse_wire_float_dtype(raw.wire_dtype);
        if (dtype == g128::ScaleDtype::none) {
            throw std::runtime_error("hy4 pack source: expected float tensor for " + hf_name + " (got " + raw.wire_dtype + ")");
        }
        std::uint64_t elems = 1ULL;
        for (const auto d : gguf_dims) elems *= d;
        const std::uint64_t expected_src_bytes = elems * g128::scale_dtype_bytes(dtype);
        if (raw.payload.range.bytes != expected_src_bytes) {
            throw std::runtime_error("hy4 pack source: byte size mismatch for " + hf_name);
        }
        Record rec;
        rec.op = Op::direct_f32;
        rec.hf_name = std::move(hf_name);
        rec.rows = elems;
        add_entry(TensorDesc{std::move(canonical), TensorEncoding::f32, kGgmlF32, std::move(gguf_dims), elems * 4U, false},
                  std::move(rec));
    }

    void add_direct_bf16(std::string canonical, std::string hf_name, std::uint64_t rows, std::uint64_t cols) {
        const auto& raw = require_raw(hf_name);
        const auto dtype = parse_wire_float_dtype(raw.wire_dtype);
        if (dtype == g128::ScaleDtype::none) {
            throw std::runtime_error("hy4 pack source: expected float tensor for " + hf_name + " (got " + raw.wire_dtype + ")");
        }
        if (raw.payload.range.bytes != rows * cols * g128::scale_dtype_bytes(dtype)) {
            throw std::runtime_error("hy4 pack source: byte size mismatch for " + hf_name);
        }
        Record rec;
        rec.op = Op::direct_bf16;
        rec.hf_name = std::move(hf_name);
        rec.rows = rows;
        rec.cols = cols;
        add_entry(TensorDesc{std::move(canonical), TensorEncoding::bf16, kGgmlBf16, {cols, rows}, rows * cols * 2U, false},
                  std::move(rec));
    }

    void add_linear_q8(std::string canonical, std::string full_module_name, std::uint64_t rows, std::uint64_t cols) {
        const bool is_fp8 = validate_linear_matrix(full_module_name, rows, cols);
        Record rec;
        rec.op = Op::linear_to_q8;
        rec.hf_name = std::move(full_module_name);
        rec.rows = rows;
        rec.cols = cols;
        rec.is_fp8 = is_fp8;
        const std::uint64_t out_bytes = rows * q8_row_bytes(cols);
        add_entry(TensorDesc{std::move(canonical), TensorEncoding::q8_0, kGgmlQ8_0, {cols, rows}, out_bytes, true},
                  std::move(rec));
    }

    void build_catalog() {
        const auto& c = config_;
        const std::uint64_t h = c.hidden;

        // Global tensors.
        add_direct_bf16("token_embd.weight", hf_path("model.embed_tokens.weight"), c.vocab, h);
        add_direct_bf16("output.weight", hf_path("lm_head.weight"), c.vocab, h);
        add_direct_f32("output_norm.weight", hf_path("model.norm.weight"), {h});
        add_direct_f32("output_hc_fn.weight", hf_path("model.hc_head.hc_head_fn"), {4U * h, 4U});
        add_direct_f32("output_hc_base.weight", hf_path("model.hc_head.hc_head_base"), {4U});
        add_direct_f32("output_hc_scale.weight", hf_path("model.hc_head.hc_head_scale"), {1U});

        // Per-layer tensors.
        for (std::uint32_t l = 0; l < c.layers; ++l) {
            const std::string lp = layer_prefix(l);
            const std::uint64_t H = c.heads[l];

            // Norms & sinks.
            add_direct_f32(blk(l, "attn_norm.weight"), lp + "input_layernorm.weight", {h});
            add_direct_f32(blk(l, "ffn_norm.weight"), lp + "post_attention_layernorm.weight", {h});
            add_direct_f32(blk(l, "attn_q_a_norm.weight"), lp + "self_attn.q_a_layernorm.weight", {c.q_lora});
            add_direct_f32(blk(l, "attn_kv_a_norm.weight"), lp + "self_attn.kv_a_layernorm.weight", {c.kv_lora});
            add_direct_f32(blk(l, "post_attention_norm.weight"), lp + "self_attn.post_proj_norm.weight", {h});
            if (c.dense[l]) {
                add_direct_f32(blk(l, "post_ffw_norm.weight"), lp + "mlp.post_fc2_norm.weight", {h});
            } else {
                add_direct_f32(blk(l, "post_ffw_norm.weight"), lp + "mlp.combine_output_norm.weight", {h});
            }
            add_direct_f32(blk(l, "attn_sinks.weight"), lp + "self_attn.learnable_sink_param", {H});

            // Hyper-connections.
            add_direct_f32(blk(l, "hc_attn_fn.weight"), lp + "hc_attn_layer.hc_pre.hc_fn", {4U * h, 8U});
            add_direct_f32(blk(l, "hc_attn_base.weight"), lp + "hc_attn_layer.hc_pre.hc_base", {8U});
            add_direct_f32(blk(l, "hc_attn_scale.weight"), lp + "hc_attn_layer.hc_pre.hc_scale", {2U});
            add_direct_f32(blk(l, "hc_ffn_fn.weight"), lp + "hc_mlp_layer.hc_pre.hc_fn", {4U * h, 8U});
            add_direct_f32(blk(l, "hc_ffn_base.weight"), lp + "hc_mlp_layer.hc_pre.hc_base", {8U});
            add_direct_f32(blk(l, "hc_ffn_scale.weight"), lp + "hc_mlp_layer.hc_pre.hc_scale", {2U});

            // MLA attention projections.
            add_linear_q8(blk(l, "attn_q_a.weight"), lp + "self_attn.q_a_proj", c.q_lora, h);
            add_linear_q8(blk(l, "attn_kv_a_mqa.weight"), lp + "self_attn.kv_a_proj_with_mqa",
                          std::uint64_t{c.kv_lora} + c.qk_rope, h);
            add_linear_q8(blk(l, "attn_q_b.weight"), lp + "self_attn.q_b_proj", H * c.qk_head(), c.q_lora);
            add_linear_q8(blk(l, "attn_gate.weight"), lp + "self_attn.linear_gate", H * c.v_head, h);
            add_linear_q8(blk(l, "attn_output.weight"), lp + "self_attn.o_proj", h, H * c.v_head);

            // kv_b_proj split -> attn_k_b (transposed [kl][nope] per head) + attn_v_b ([vd][kl] per head).
            {
                const std::string kvb_mod = lp + "self_attn.kv_b_proj";
                const std::uint64_t total_rows = H * (std::uint64_t{c.qk_nope} + c.v_head);
                const bool kvb_is_fp8 = validate_linear_matrix(kvb_mod, total_rows, c.kv_lora);
                {
                    Record rec;
                    rec.op = Op::kv_b_k_transpose_q8;
                    rec.hf_name = kvb_mod;
                    rec.layer = l;
                    rec.heads = H;
                    rec.rows = c.kv_lora;
                    rec.cols = c.qk_nope;
                    rec.is_fp8 = kvb_is_fp8;
                    const std::uint64_t kb_bytes = H * c.kv_lora * q8_row_bytes(c.qk_nope);
                    add_entry(TensorDesc{blk(l, "attn_k_b.weight"), TensorEncoding::q8_0, kGgmlQ8_0,
                                         {c.qk_nope, c.kv_lora, H}, kb_bytes, true},
                              std::move(rec));
                }
                {
                    Record rec;
                    rec.op = Op::kv_b_v_slice_q8;
                    rec.hf_name = kvb_mod;
                    rec.layer = l;
                    rec.heads = H;
                    rec.rows = c.v_head;
                    rec.cols = c.kv_lora;
                    rec.is_fp8 = kvb_is_fp8;
                    const std::uint64_t vb_bytes = H * c.v_head * q8_row_bytes(c.kv_lora);
                    add_entry(TensorDesc{blk(l, "attn_v_b.weight"), TensorEncoding::q8_0, kGgmlQ8_0,
                                         {c.kv_lora, c.v_head, H}, vb_bytes, true},
                              std::move(rec));
                }
            }

            // Compressed indexer (DSA layers only).
            if (c.indexed[l]) {
                const std::string ip = lp + "self_attn.compressed_indexer.";
                add_direct_f32(blk(l, "indexer.k_norm.weight"), ip + "token_key_norm.weight", {c.index_dim});
                add_direct_f32(blk(l, "indexer_compressor_ape.weight"), ip + "intra_group_ape", {c.index_dim, c.index_ratio});
                add_direct_f32(blk(l, "indexer_compressor_norm.weight"), ip + "key_norm.weight", {c.index_dim});
                add_linear_q8(blk(l, "indexer.attn_k.weight"), ip + "token_key_projection", c.index_dim, h);
                add_linear_q8(blk(l, "indexer.attn_q_b.weight"), ip + "query_projection",
                              std::uint64_t{c.index_heads} * c.index_dim, c.q_lora);
                add_linear_q8(blk(l, "indexer.proj.weight"), ip + "head_weight_projection", c.index_heads, h);
                add_linear_q8(blk(l, "indexer_compressor_gate.weight"), ip + "key_gate_projection", c.index_dim, c.index_dim);
                add_linear_q8(blk(l, "indexer_compressor_value.weight"), ip + "key_value_projection", c.index_dim, c.index_dim);
            }

            // Dense FFN vs LatentMoE.
            if (c.dense[l]) {
                add_linear_q8(blk(l, "ffn_gate.weight"), lp + "mlp.gate_proj", c.dense_ff, h);
                add_linear_q8(blk(l, "ffn_up.weight"), lp + "mlp.up_proj", c.dense_ff, h);
                add_linear_q8(blk(l, "ffn_down.weight"), lp + "mlp.down_proj", h, c.dense_ff);
            } else {
                // Router stays exact BF16 (lossless from HF BF16; matches hy4_hip_forward compact_router BF16 path).
                add_direct_bf16(blk(l, "ffn_gate_inp.weight"), lp + "mlp.gate.weight", c.experts, h);
                add_direct_f32(blk(l, "exp_probs_b.bias"), lp + "mlp.gate.e_score_correction_bias", {c.experts});
                add_linear_q8(blk(l, "ffn_routed_down.weight"), lp + "mlp.routed_expert_down_proj", c.latent, h);
                add_linear_q8(blk(l, "ffn_routed_up.weight"), lp + "mlp.routed_expert_up_proj", h, c.latent);
                add_linear_q8(blk(l, "ffn_gate_shexp.weight"), lp + "mlp.shared_experts.gate_proj", c.shared_ff, h);
                add_linear_q8(blk(l, "ffn_up_shexp.weight"), lp + "mlp.shared_experts.up_proj", c.shared_ff, h);
                add_linear_q8(blk(l, "ffn_down_shexp.weight"), lp + "mlp.shared_experts.down_proj", h, c.shared_ff);

                // Routed experts: native INT4 g128 68 B/group row-blocks (fused rank-3 OR per-expert rank-2).
                const std::string ep = lp + "mlp.experts";
                const auto* fused_gu = checkpoint_.find(ep + ".gate_up_proj_packed");
                const auto* fused_dn = checkpoint_.find(ep + ".down_proj_packed");
                if ((fused_gu != nullptr) != (fused_dn != nullptr)) {
                    throw std::runtime_error("hy4 pack source: incomplete fused expert bank at layer " + std::to_string(l) +
                                             " (found " + (fused_gu ? fused_gu->name : fused_dn->name) +
                                             ", missing " + (fused_gu ? (ep + ".down_proj_packed") : (ep + ".gate_up_proj_packed")) + ")");
                }
                const bool is_fused = (fused_gu != nullptr && fused_dn != nullptr);

                if (is_fused) {
                    w::Int4G128BankView gu_view, dn_view;
                    if (const auto st = w::bind_int4_g128_bank(checkpoint_, *fused_gu, gu_view); !st) {
                        throw std::runtime_error("hy4 pack source: bind_int4_g128_bank failed for " + fused_gu->name + ": " + st.detail);
                    }
                    if (gu_view.experts != c.experts || gu_view.rows != 2U * std::size_t{c.expert_ff} || gu_view.columns != c.latent) {
                        throw std::runtime_error("hy4 pack source: gate_up_proj_packed shape mismatch at layer " + std::to_string(l));
                    }
                    if (const auto st = w::bind_int4_g128_bank(checkpoint_, *fused_dn, dn_view); !st) {
                        throw std::runtime_error("hy4 pack source: bind_int4_g128_bank failed for " + fused_dn->name + ": " + st.detail);
                    }
                    if (dn_view.experts != c.experts || dn_view.rows != c.latent || dn_view.columns != c.expert_ff) {
                        throw std::runtime_error("hy4 pack source: down_proj_packed shape mismatch at layer " + std::to_string(l));
                    }
                } else {
                    // Validate per-expert INT4 g128 layout via compressed_tensors helper when quantization_config is present.
                    if (hf_config_.has_quantization_config) {
                        for (const auto& [proj, erows, ecols] : std::array<std::tuple<w::CompressedExpertProjection, std::uint64_t, std::uint64_t>, 3>{
                                 {{w::CompressedExpertProjection::gate_proj, c.expert_ff, c.latent},
                                  {w::CompressedExpertProjection::up_proj, c.expert_ff, c.latent},
                                  {w::CompressedExpertProjection::down_proj, c.latent, c.expert_ff}}}) {
                            if (const auto st = w::validate_compressed_expert_bank(
                                    hf_config_.quant_config, checkpoint_, ep, proj, c.experts, erows, ecols);
                                !st) {
                                throw std::runtime_error("hy4 pack source: expert bank validation failed at layer " +
                                                         std::to_string(l) + ": " + st.detail);
                            }
                        }
                    } else {
                        for (std::uint32_t e = 0; e < c.experts; ++e) {
                            const std::string ex = ep + "." + std::to_string(e) + ".";
                            for (const auto& [pname, erows, ecols] : std::array<std::tuple<const char*, std::uint64_t, std::uint64_t>, 3>{
                                     {{"gate_proj", c.expert_ff, c.latent},
                                      {"up_proj", c.expert_ff, c.latent},
                                      {"down_proj", c.latent, c.expert_ff}}}) {
                                const std::string wname = ex + pname + ".weight_packed";
                                w::PackMatrixSource pms;
                                if (const auto st = w::PackMatrixSource::bind(checkpoint_, require_raw(wname), pms); !st) {
                                    throw std::runtime_error("hy4 pack source: per-expert bind failed for " + wname + ": " + st.detail);
                                }
                                if (pms.encoding != w::PackMatrixSource::Encoding::int4_g128 ||
                                    pms.rows != erows || pms.columns != ecols) {
                                    throw std::runtime_error("hy4 pack source: per-expert shape/encoding mismatch for " + wname);
                                }
                            }
                        }
                    }
                }

                const auto add_expert = [&](std::string canonical, ExpertPart part, std::uint64_t erows, std::uint64_t ecols) {
                    Record rec;
                    rec.op = Op::experts_int4_g128;
                    rec.hf_name = is_fused
                        ? (part == ExpertPart::down ? (ep + ".down_proj_packed") : (ep + ".gate_up_proj_packed"))
                        : ep;
                    rec.aux_name = ep;
                    rec.layer = l;
                    rec.heads = c.experts;
                    rec.rows = erows;
                    rec.cols = ecols;
                    rec.expert_part = part;
                    rec.expert_fused_bank = is_fused;
                    const std::uint64_t bytes = std::uint64_t{c.experts} * erows * g128::row_block_bytes(static_cast<std::size_t>(ecols));
                    add_entry(TensorDesc{std::move(canonical), TensorEncoding::int4_g128, kTensorTypeInt4G128,
                                         {ecols, erows, c.experts}, bytes, false},
                              std::move(rec));
                };
                add_expert(blk(l, "ffn_gate_exps.weight"), ExpertPart::gate, c.expert_ff, c.latent);
                add_expert(blk(l, "ffn_up_exps.weight"), ExpertPart::up, c.expert_ff, c.latent);
                add_expert(blk(l, "ffn_down_exps.weight"), ExpertPart::down, c.latent, c.expert_ff);
            }
        }

        // Engram layers (in ascending layer order, matching c.engram_layers).
        const std::uint64_t eheads = c.engram_heads();
        const std::uint64_t edim = c.engram_dim;
        const std::uint64_t ein = eheads * edim;
        engram_.tables.clear();
        engram_.row_format = engram::RowFormat{c.engram_dim, engram::RowScale::bf16};

        for (std::size_t ord = 0; ord < c.engram_layers.size(); ++ord) {
            const std::uint32_t l = c.engram_layers[ord];
            const std::string ep = layer_prefix(l) + "engram_layer.";

            // 1. Engram table on SSD (BF16 [rows, edim] -> 192 B/row).
            const std::string table_name = ep + "multi_head_embedding.embedding.weight";
            const auto& table_raw = require_raw(table_name);
            if (table_raw.wire_dtype != "BF16" || table_raw.extents.size() != 2U || table_raw.extents[1] != edim) {
                throw std::runtime_error("hy4 pack source: expected BF16 [rows, " + std::to_string(edim) +
                                         "] for " + table_name);
            }
            const std::uint64_t expected_rows = [&] {
                std::uint64_t sum = 0ULL;
                for (std::uint64_t k = 0; k < eheads; ++k) sum += c.head_sizes[ord * eheads + k];
                return sum;
            }();
            if (table_raw.extents[0] != expected_rows) {
                throw std::runtime_error("hy4 pack source: Engram table row count mismatch for " + table_name);
            }
            if (!table_raw.payload.source || table_raw.payload.source->shard_name().empty()) {
                throw std::runtime_error("hy4 pack source: Engram table has no backing shard file: " + table_name);
            }
            const std::filesystem::path shard_path = checkpoint_dir_ / table_raw.payload.source->shard_name();
            engram_.tables.push_back(engram::Table{table_raw.payload.range.offset, expected_rows, shard_path});

            // 2. engram_kv.weight: concat key_projs.{0..3}.weight THEN value_proj.weight (Q8_0, {ein, 5*h}).
            {
                Record rec;
                rec.op = Op::engram_kv_concat_q8;
                rec.layer = l;
                rec.rows = h;
                rec.cols = ein;
                rec.sources.reserve(5U);
                rec.source_is_fp8.reserve(5U);
                for (std::uint32_t copy = 0; copy < 4U; ++copy) {
                    const std::string mod_name = ep + "key_projs." + std::to_string(copy);
                    const bool is_fp8 = validate_linear_matrix(mod_name, h, ein);
                    rec.sources.push_back(mod_name);
                    rec.source_is_fp8.push_back(is_fp8 ? 1U : 0U);
                }
                {
                    const std::string mod_name = ep + "value_proj";
                    const bool is_fp8 = validate_linear_matrix(mod_name, h, ein);
                    rec.sources.push_back(mod_name);
                    rec.source_is_fp8.push_back(is_fp8 ? 1U : 0U);
                }
                const std::uint64_t bytes = 5U * h * q8_row_bytes(ein);
                add_entry(TensorDesc{blk(l, "engram_kv.weight"), TensorEncoding::q8_0, kGgmlQ8_0, {ein, 5U * h}, bytes, true},
                          std::move(rec));
            }

            // 3. engram_kv_b.weight: concat key_projs.{0..3}.bias THEN value_proj.bias (F32, {h, 5}).
            {
                Record rec;
                rec.op = Op::engram_kv_bias_concat_f32;
                rec.layer = l;
                rec.rows = h;
                rec.sources.reserve(5U);
                for (std::uint32_t copy = 0; copy < 4U; ++copy) {
                    const std::string src_name = ep + "key_projs." + std::to_string(copy) + ".bias";
                    require_float_raw(src_name, h);
                    rec.sources.push_back(src_name);
                }
                {
                    const std::string src_name = ep + "value_proj.bias";
                    require_float_raw(src_name, h);
                    rec.sources.push_back(src_name);
                }
                add_entry(TensorDesc{blk(l, "engram_kv_b.weight"), TensorEncoding::f32, kGgmlF32, {h, 5U}, 5U * h * 4U, false},
                          std::move(rec));
            }

            // 4. engram_gate.weight: fold norm_key.{0..3}.weight * norm_query.{0..3}.weight (F32, {h, 4}).
            {
                Record rec;
                rec.op = Op::engram_gate_fold_f32;
                rec.layer = l;
                rec.rows = h;
                rec.sources.reserve(4U);
                rec.fold_partner.reserve(4U);
                for (std::uint32_t copy = 0; copy < 4U; ++copy) {
                    const std::string nk = ep + "norm_key." + std::to_string(copy) + ".weight";
                    const std::string nq = ep + "norm_query." + std::to_string(copy) + ".weight";
                    require_float_raw(nk, h);
                    require_float_raw(nq, h);
                    rec.sources.push_back(nk);
                    rec.fold_partner.push_back(nq);
                }
                add_entry(TensorDesc{blk(l, "engram_gate.weight"), TensorEncoding::f32, kGgmlF32, {h, 4U}, 4U * h * 4U, false},
                          std::move(rec));
            }

            // 5. engram_hc_scale.weight: stack unified_per_hc_scales.{0..3} (F32, {h, 4}).
            {
                Record rec;
                rec.op = Op::engram_stack_f32;
                rec.layer = l;
                rec.rows = h;
                rec.sources.reserve(4U);
                for (std::uint32_t copy = 0; copy < 4U; ++copy) {
                    const std::string sc = ep + "unified_per_hc_scales." + std::to_string(copy);
                    require_float_raw(sc, h);
                    rec.sources.push_back(sc);
                }
                add_entry(TensorDesc{blk(l, "engram_hc_scale.weight"), TensorEncoding::f32, kGgmlF32, {h, 4U}, 4U * h * 4U, false},
                          std::move(rec));
            }

            // 6. engram_lookup_norm.weight: stack lookup_per_head_norms.{0..eheads-1}.weight (F32, {edim, eheads}).
            {
                Record rec;
                rec.op = Op::engram_stack_f32;
                rec.layer = l;
                rec.rows = edim;
                rec.sources.reserve(static_cast<std::size_t>(eheads));
                for (std::uint64_t hd = 0; hd < eheads; ++hd) {
                    const std::string ln = ep + "lookup_per_head_norms." + std::to_string(hd) + ".weight";
                    require_float_raw(ln, edim);
                    rec.sources.push_back(ln);
                }
                add_entry(TensorDesc{blk(l, "engram_lookup_norm.weight"), TensorEncoding::f32, kGgmlF32,
                                     {edim, eheads}, eheads * edim * 4U, false},
                          std::move(rec));
            }

            // 7. engram_pre_gamma.weight: unified_pre_gamma (F32, {h}).
            add_direct_f32(blk(l, "engram_pre_gamma.weight"), ep + "unified_pre_gamma", {h});
        }
    }

    // ---- Streaming emitters (all bounded host memory) ----

    void stream_direct_f32(const Record& rec, const TensorChunkSink& sink) const {
        const auto& raw = require_raw(rec.hf_name);
        const auto dtype = parse_wire_float_dtype(raw.wire_dtype);
        const std::size_t elem = g128::scale_dtype_bytes(dtype);
        const std::uint64_t total_elems = rec.rows;
        constexpr std::uint64_t kElemsPerChunk = 1ULL << 20U;  // 4 MiB output chunk
        std::vector<std::uint8_t> in_buf;
        std::vector<float> out_buf;
        for (std::uint64_t pos = 0; pos < total_elems; pos += kElemsPerChunk) {
            const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(kElemsPerChunk, total_elems - pos));
            w::Slice sub;
            if (const auto st = w::subslice(raw.payload, {pos * elem, n * elem}, sub); !st) {
                throw std::runtime_error("hy4 pack source: subslice failed for " + rec.hf_name + ": " + st.detail);
            }
            in_buf.resize(n * elem);
            read_slice_exact(sub, in_buf, rec.hf_name);
            if (dtype == g128::ScaleDtype::f32) {
                sink(pos * 4U, in_buf);
            } else {
                out_buf.resize(n);
                decode_float_bytes_to_f32(in_buf, dtype, out_buf);
                sink(pos * 4U, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(out_buf.data()), n * 4U));
            }
        }
    }

    void stream_direct_bf16(const Record& rec, const TensorChunkSink& sink) const {
        const auto& raw = require_raw(rec.hf_name);
        const auto dtype = parse_wire_float_dtype(raw.wire_dtype);
        const std::size_t elem = g128::scale_dtype_bytes(dtype);
        const std::uint64_t total_elems = rec.rows * rec.cols;
        constexpr std::uint64_t kElemsPerChunk = 2ULL << 20U;  // 4 MiB BF16 output chunk
        std::vector<std::uint8_t> in_buf;
        std::vector<std::uint8_t> out_buf;
        for (std::uint64_t pos = 0; pos < total_elems; pos += kElemsPerChunk) {
            const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(kElemsPerChunk, total_elems - pos));
            w::Slice sub;
            if (const auto st = w::subslice(raw.payload, {pos * elem, n * elem}, sub); !st) {
                throw std::runtime_error("hy4 pack source: subslice failed for " + rec.hf_name + ": " + st.detail);
            }
            in_buf.resize(n * elem);
            read_slice_exact(sub, in_buf, rec.hf_name);
            if (dtype == g128::ScaleDtype::bf16) {
                sink(pos * 2U, in_buf);
            } else {
                out_buf.resize(n * 2U);
                for (std::size_t i = 0; i < n; ++i) {
                    const float v = g128::decode_scale(in_buf.data() + i * elem, dtype);
                    const std::uint16_t b = sf::bf16_encode(v);
                    g128::write_u16_le(out_buf.data() + i * 2U, b);
                }
                sink(pos * 2U, out_buf);
            }
        }
    }

    void stream_float_matrix_to_q8(const w::RawTensor& raw, std::uint64_t rows, std::uint64_t cols,
                                   std::uint64_t dst_base_offset, const TensorChunkSink& sink) const {
        const auto dtype = parse_wire_float_dtype(raw.wire_dtype);
        const std::size_t elem = g128::scale_dtype_bytes(dtype);
        const std::uint64_t dst_row_bytes = q8_row_bytes(cols);
        std::vector<std::uint8_t> in_buf;
        std::vector<float> f32_buf;
        std::vector<std::uint8_t> q8_buf;
        for (std::uint64_t r0 = 0; r0 < rows; r0 += kLinearChunkRows) {
            const std::size_t nr = static_cast<std::size_t>(std::min<std::uint64_t>(kLinearChunkRows, rows - r0));
            const std::size_t in_bytes = nr * static_cast<std::size_t>(cols) * elem;
            w::Slice sub;
            if (const auto st = w::subslice(raw.payload, {r0 * cols * elem, in_bytes}, sub); !st) {
                throw std::runtime_error("hy4 pack source: subslice failed for " + raw.name + ": " + st.detail);
            }
            in_buf.resize(in_bytes);
            read_slice_exact(sub, in_buf, raw.name);
            f32_buf.resize(nr * static_cast<std::size_t>(cols));
            decode_float_bytes_to_f32(in_buf, dtype, f32_buf);
            q8_buf.resize(nr * static_cast<std::size_t>(dst_row_bytes));
            quantize_f32_rows_to_q8_0(f32_buf.data(), nr, static_cast<std::size_t>(cols), q8_buf.data());
            sink(dst_base_offset + r0 * dst_row_bytes, q8_buf);
        }
    }

    void stream_fp8_matrix_to_q8(const std::string& full_module_name, std::uint64_t rows, std::uint64_t cols,
                                 std::uint64_t dst_base_offset, const TensorChunkSink& sink) const {
        // FP8 128x128 block-quantized linear -> streamed in 128-row chunks (aligned to block height) to Q8_0.
        const auto view = bind_fp8_matrix(full_module_name, rows, cols);
        const auto scales_f32 = read_fp8_scales_f32(view, full_module_name);
        const std::size_t scale_cols = (view.cols + 127U) / 128U;

        const std::uint64_t dst_row_bytes = q8_row_bytes(cols);
        std::vector<std::uint8_t> code_chunk;
        std::vector<float> f32_chunk;
        std::vector<std::uint8_t> q8_chunk;
        for (std::size_t r0 = 0; r0 < view.rows; r0 += 128U) {
            const std::size_t nr = std::min<std::size_t>(128U, view.rows - r0);
            const std::size_t sb = r0 / 128U;
            w::Slice sub;
            if (const auto st = w::subslice(view.codes, {std::uint64_t{r0} * view.cols, std::uint64_t{nr} * view.cols}, sub); !st) {
                throw std::runtime_error("hy4 pack source: FP8 subslice failed for " + full_module_name + ": " + st.detail);
            }
            code_chunk.resize(nr * view.cols);
            read_slice_exact(sub, code_chunk, view.weight_name);
            f32_chunk.resize(nr * view.cols);
            for (std::size_t r = 0; r < nr; ++r) {
                const std::uint8_t* src_row = code_chunk.data() + r * view.cols;
                float* dst_row = f32_chunk.data() + r * view.cols;
                const float* sc_row = scales_f32.data() + sb * scale_cols;
                for (std::size_t c0 = 0; c0 < view.cols; c0 += 128U) {
                    const float sc = sc_row[c0 / 128U];
                    const std::size_t nc = std::min<std::size_t>(128U, view.cols - c0);
                    for (std::size_t j = 0; j < nc; ++j) {
                        const std::uint8_t code = src_row[c0 + j];
                        if (sf::e4m3_is_nan(code)) {
                            throw std::runtime_error("hy4 pack source: NaN FP8 code in " + full_module_name);
                        }
                        dst_row[c0 + j] = sf::e4m3(code) * sc;
                    }
                }
            }
            q8_chunk.resize(nr * static_cast<std::size_t>(dst_row_bytes));
            quantize_f32_rows_to_q8_0(f32_chunk.data(), nr, view.cols, q8_chunk.data());
            sink(dst_base_offset + std::uint64_t{r0} * dst_row_bytes, q8_chunk);
        }
    }

    void stream_linear_q8(const Record& rec, const TensorChunkSink& sink) const {
        if (!rec.is_fp8) {
            stream_float_matrix_to_q8(require_raw(rec.hf_name + ".weight"), rec.rows, rec.cols, 0ULL, sink);
            return;
        }
        stream_fp8_matrix_to_q8(rec.hf_name, rec.rows, rec.cols, 0ULL, sink);
    }

    // kv_b [H][nope + vd][kl]: K block per head transposed to [kl][nope] (matching hy4_dfly_pack.cpp:101-112).
    void stream_kv_b_k_q8(const Record& rec, const TensorChunkSink& sink) const {
        const std::uint64_t H = rec.heads;
        const std::uint64_t kl = config_.kv_lora;
        const std::uint64_t nope = config_.qk_nope;
        const std::uint64_t vd = config_.v_head;
        const std::uint64_t kb_head_bytes = kl * q8_row_bytes(nope);

        std::vector<float> src_f32(static_cast<std::size_t>(nope * kl));
        std::vector<float> kb_t(static_cast<std::size_t>(kl * nope));
        std::vector<std::uint8_t> q8_head(static_cast<std::size_t>(kb_head_bytes));

        if (rec.is_fp8) {
            const auto view = bind_fp8_matrix(rec.hf_name, H * (nope + vd), kl);
            const auto scales_f32 = read_fp8_scales_f32(view, rec.hf_name);
            const std::size_t scale_cols = (view.cols + 127U) / 128U;
            std::vector<std::uint8_t> raw_k(static_cast<std::size_t>(nope * kl));
            for (std::uint64_t hd = 0; hd < H; ++hd) {
                const std::uint64_t r0 = hd * (nope + vd);
                w::Slice sub;
                if (const auto st = w::subslice(view.codes, {r0 * kl, nope * kl}, sub); !st) {
                    throw std::runtime_error("hy4 pack source: kv_b FP8 K subslice failed: " + st.detail);
                }
                read_slice_exact(sub, raw_k, view.weight_name);
                for (std::uint64_t n = 0; n < nope; ++n) {
                    const float* sc_row = scales_f32.data() + static_cast<std::size_t>((r0 + n) / 128U) * scale_cols;
                    const std::uint8_t* c_row = raw_k.data() + static_cast<std::size_t>(n * kl);
                    float* dst_row = src_f32.data() + static_cast<std::size_t>(n * kl);
                    for (std::uint64_t j = 0; j < kl; ++j) {
                        const std::uint8_t code = c_row[j];
                        if (sf::e4m3_is_nan(code)) {
                            throw std::runtime_error("hy4 pack source: NaN FP8 code in " + rec.hf_name);
                        }
                        dst_row[j] = sf::e4m3(code) * sc_row[static_cast<std::size_t>(j / 128U)];
                    }
                }
                for (std::uint64_t j = 0; j < kl; ++j) {
                    for (std::uint64_t n = 0; n < nope; ++n) {
                        kb_t[static_cast<std::size_t>(j * nope + n)] = src_f32[static_cast<std::size_t>(n * kl + j)];
                    }
                }
                quantize_f32_rows_to_q8_0(kb_t.data(), static_cast<std::size_t>(kl), static_cast<std::size_t>(nope), q8_head.data());
                sink(hd * kb_head_bytes, q8_head);
            }
            return;
        }

        const std::string weight_name = rec.hf_name + ".weight";
        const auto& raw = require_raw(weight_name);
        const auto dtype = parse_wire_float_dtype(raw.wire_dtype);
        const std::size_t elem = g128::scale_dtype_bytes(dtype);
        const std::uint64_t head_src_stride = (nope + vd) * kl * elem;
        const std::size_t k_src_bytes = static_cast<std::size_t>(nope * kl * elem);
        std::vector<std::uint8_t> raw_k(k_src_bytes);

        for (std::uint64_t hd = 0; hd < H; ++hd) {
            w::Slice sub;
            if (const auto st = w::subslice(raw.payload, {hd * head_src_stride, k_src_bytes}, sub); !st) {
                throw std::runtime_error("hy4 pack source: kv_b K subslice failed: " + st.detail);
            }
            read_slice_exact(sub, raw_k, weight_name);
            decode_float_bytes_to_f32(raw_k, dtype, src_f32);
            for (std::uint64_t j = 0; j < kl; ++j) {
                for (std::uint64_t n = 0; n < nope; ++n) {
                    kb_t[static_cast<std::size_t>(j * nope + n)] = src_f32[static_cast<std::size_t>(n * kl + j)];
                }
            }
            quantize_f32_rows_to_q8_0(kb_t.data(), static_cast<std::size_t>(kl), static_cast<std::size_t>(nope), q8_head.data());
            sink(hd * kb_head_bytes, q8_head);
        }
    }

    // kv_b [H][nope + vd][kl]: V block per head [vd][kl] (matching hy4_dfly_pack.cpp:101-112).
    void stream_kv_b_v_q8(const Record& rec, const TensorChunkSink& sink) const {
        const std::uint64_t H = rec.heads;
        const std::uint64_t kl = config_.kv_lora;
        const std::uint64_t nope = config_.qk_nope;
        const std::uint64_t vd = config_.v_head;
        const std::uint64_t vb_head_bytes = vd * q8_row_bytes(kl);

        std::vector<float> src_f32(static_cast<std::size_t>(vd * kl));
        std::vector<std::uint8_t> q8_head(static_cast<std::size_t>(vb_head_bytes));

        if (rec.is_fp8) {
            const auto view = bind_fp8_matrix(rec.hf_name, H * (nope + vd), kl);
            const auto scales_f32 = read_fp8_scales_f32(view, rec.hf_name);
            const std::size_t scale_cols = (view.cols + 127U) / 128U;
            std::vector<std::uint8_t> raw_v(static_cast<std::size_t>(vd * kl));
            for (std::uint64_t hd = 0; hd < H; ++hd) {
                const std::uint64_t r0 = hd * (nope + vd) + nope;
                w::Slice sub;
                if (const auto st = w::subslice(view.codes, {r0 * kl, vd * kl}, sub); !st) {
                    throw std::runtime_error("hy4 pack source: kv_b FP8 V subslice failed: " + st.detail);
                }
                read_slice_exact(sub, raw_v, view.weight_name);
                for (std::uint64_t v = 0; v < vd; ++v) {
                    const float* sc_row = scales_f32.data() + static_cast<std::size_t>((r0 + v) / 128U) * scale_cols;
                    const std::uint8_t* c_row = raw_v.data() + static_cast<std::size_t>(v * kl);
                    float* dst_row = src_f32.data() + static_cast<std::size_t>(v * kl);
                    for (std::uint64_t j = 0; j < kl; ++j) {
                        const std::uint8_t code = c_row[j];
                        if (sf::e4m3_is_nan(code)) {
                            throw std::runtime_error("hy4 pack source: NaN FP8 code in " + rec.hf_name);
                        }
                        dst_row[j] = sf::e4m3(code) * sc_row[static_cast<std::size_t>(j / 128U)];
                    }
                }
                quantize_f32_rows_to_q8_0(src_f32.data(), static_cast<std::size_t>(vd), static_cast<std::size_t>(kl), q8_head.data());
                sink(hd * vb_head_bytes, q8_head);
            }
            return;
        }

        const std::string weight_name = rec.hf_name + ".weight";
        const auto& raw = require_raw(weight_name);
        const auto dtype = parse_wire_float_dtype(raw.wire_dtype);
        const std::size_t elem = g128::scale_dtype_bytes(dtype);
        const std::uint64_t head_src_stride = (nope + vd) * kl * elem;
        const std::uint64_t v_offset_in_head = nope * kl * elem;
        const std::size_t v_src_bytes = static_cast<std::size_t>(vd * kl * elem);
        std::vector<std::uint8_t> raw_v(v_src_bytes);

        for (std::uint64_t hd = 0; hd < H; ++hd) {
            w::Slice sub;
            if (const auto st = w::subslice(raw.payload, {hd * head_src_stride + v_offset_in_head, v_src_bytes}, sub); !st) {
                throw std::runtime_error("hy4 pack source: kv_b V subslice failed: " + st.detail);
            }
            read_slice_exact(sub, raw_v, weight_name);
            decode_float_bytes_to_f32(raw_v, dtype, src_f32);
            quantize_f32_rows_to_q8_0(src_f32.data(), static_cast<std::size_t>(vd), static_cast<std::size_t>(kl), q8_head.data());
            sink(hd * vb_head_bytes, q8_head);
        }
    }

    // Stream INT4 g128 experts one expert at a time directly into native 68 B/group row-blocks.
    // Never materializes a full bank in host RAM and never converts scales to FP16/Q4_0.
    void stream_experts_int4_g128(const Record& rec, const TensorChunkSink& sink) const {
        const std::size_t E = static_cast<std::size_t>(rec.heads);
        const std::size_t erows = static_cast<std::size_t>(rec.rows);
        const std::size_t ecols = static_cast<std::size_t>(rec.cols);
        const std::size_t dst_row_bytes = g128::row_block_bytes(ecols);
        const std::size_t dst_expert_bytes = erows * dst_row_bytes;
        const std::size_t code_row_bytes = (ecols / g128::kPackFactor) * 4U;

        std::vector<std::uint8_t> code_buf(erows * code_row_bytes);
        std::vector<std::uint8_t> scale_buf;
        std::vector<std::uint8_t> out_expert(dst_expert_bytes);

        if (rec.expert_fused_bank) {
            w::Int4G128BankView bank;
            if (const auto st = w::bind_int4_g128_bank(checkpoint_, require_raw(rec.hf_name), bank); !st) {
                throw std::runtime_error("hy4 pack source: bind_int4_g128_bank failed for " + rec.hf_name + ": " + st.detail);
            }
            const std::size_t s_elem = g128::scale_dtype_bytes(bank.scale_dtype);
            const std::size_t scale_row_bytes = (ecols / g128::kGroupSize) * s_elem;
            scale_buf.resize(erows * scale_row_bytes);
            const std::size_t first_row = (rec.expert_part == ExpertPart::up) ? erows : 0U;

            for (std::size_t e = 0; e < E; ++e) {
                w::PackMatrixSource exp;
                const auto st = (rec.expert_part == ExpertPart::down)
                    ? w::pack_int4_g128_expert(bank, e, exp)
                    : w::pack_int4_g128_expert_rows(bank, e, first_row, erows, exp);
                if (!st) {
                    throw std::runtime_error("hy4 pack source: expert slice failed at e=" + std::to_string(e) + ": " + st.detail);
                }
                read_slice_exact(exp.codes, code_buf, rec.hf_name);
                read_slice_exact(exp.scales, scale_buf, rec.hf_name);
                for (std::size_t r = 0; r < erows; ++r) {
                    if (!g128::pack_row_blocks_from_wire(
                            std::span<const std::uint8_t>(code_buf.data() + r * code_row_bytes, code_row_bytes),
                            std::span<const std::uint8_t>(scale_buf.data() + r * scale_row_bytes, scale_row_bytes),
                            bank.scale_dtype, ecols,
                            std::span<std::uint8_t>(out_expert.data() + r * dst_row_bytes, dst_row_bytes))) {
                        throw std::runtime_error("hy4 pack source: non-finite INT4 g128 scale at " + rec.hf_name +
                                                 " expert=" + std::to_string(e) + " row=" + std::to_string(r));
                    }
                }
                sink(static_cast<std::uint64_t>(e) * dst_expert_bytes, out_expert);
            }
            return;
        }

        // Per-expert rank-2 layout: <ep>.{e}.{gate,up,down}_proj.weight_packed + .weight_scale
        const char* proj_name = rec.expert_part == ExpertPart::gate ? "gate_proj"
                              : rec.expert_part == ExpertPart::up   ? "up_proj"
                                                                    : "down_proj";
        for (std::size_t e = 0; e < E; ++e) {
            const std::string packed_name = rec.aux_name + "." + std::to_string(e) + "." + proj_name + ".weight_packed";
            w::PackMatrixSource exp;
            if (const auto st = w::PackMatrixSource::bind(checkpoint_, require_raw(packed_name), exp); !st) {
                throw std::runtime_error("hy4 pack source: per-expert bind failed for " + packed_name + ": " + st.detail);
            }
            if (exp.encoding != w::PackMatrixSource::Encoding::int4_g128 || exp.rows != erows || exp.columns != ecols) {
                throw std::runtime_error("hy4 pack source: per-expert shape/encoding mismatch for " + packed_name);
            }
            const std::size_t s_elem = g128::scale_dtype_bytes(exp.scale_dtype);
            const std::size_t scale_row_bytes = (ecols / g128::kGroupSize) * s_elem;
            scale_buf.resize(erows * scale_row_bytes);
            read_slice_exact(exp.codes, code_buf, packed_name);
            read_slice_exact(exp.scales, scale_buf, packed_name);
            for (std::size_t r = 0; r < erows; ++r) {
                if (!g128::pack_row_blocks_from_wire(
                        std::span<const std::uint8_t>(code_buf.data() + r * code_row_bytes, code_row_bytes),
                        std::span<const std::uint8_t>(scale_buf.data() + r * scale_row_bytes, scale_row_bytes),
                        exp.scale_dtype, ecols,
                        std::span<std::uint8_t>(out_expert.data() + r * dst_row_bytes, dst_row_bytes))) {
                    throw std::runtime_error("hy4 pack source: non-finite INT4 g128 scale in " + packed_name +
                                             " row=" + std::to_string(r));
                }
            }
            sink(static_cast<std::uint64_t>(e) * dst_expert_bytes, out_expert);
        }
    }

    void stream_engram_kv_q8(const Record& rec, const TensorChunkSink& sink) const {
        const std::uint64_t block_bytes = rec.rows * q8_row_bytes(rec.cols);
        for (std::size_t b = 0; b < rec.sources.size(); ++b) {
            if (b < rec.source_is_fp8.size() && rec.source_is_fp8[b] != 0U) {
                stream_fp8_matrix_to_q8(rec.sources[b], rec.rows, rec.cols, b * block_bytes, sink);
            } else {
                stream_float_matrix_to_q8(require_raw(rec.sources[b] + ".weight"), rec.rows, rec.cols, b * block_bytes, sink);
            }
        }
    }

    void stream_engram_kv_bias_f32(const Record& rec, const TensorChunkSink& sink) const {
        const std::uint64_t block_bytes = rec.rows * 4U;
        for (std::size_t b = 0; b < rec.sources.size(); ++b) {
            const auto vals = read_raw_tensor_f32(require_raw(rec.sources[b]));
            if (vals.size() != rec.rows) {
                throw std::runtime_error("hy4 pack source: engram bias length mismatch for " + rec.sources[b]);
            }
            sink(b * block_bytes,
                 std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(vals.data()), vals.size() * 4U));
        }
    }

    // Fold norm_key.{c}.weight * norm_query.{c}.weight into engram_gate.weight [4][h] F32.
    void stream_engram_gate_fold_f32(const Record& rec, const TensorChunkSink& sink) const {
        const std::uint64_t block_bytes = rec.rows * 4U;
        std::vector<float> folded(static_cast<std::size_t>(rec.rows));
        for (std::size_t c = 0; c < rec.sources.size(); ++c) {
            const auto nk = read_raw_tensor_f32(require_raw(rec.sources[c]));
            const auto nq = read_raw_tensor_f32(require_raw(rec.fold_partner[c]));
            if (nk.size() != rec.rows || nq.size() != rec.rows) {
                throw std::runtime_error("hy4 pack source: engram gate fold size mismatch for " + rec.sources[c]);
            }
            for (std::size_t i = 0; i < folded.size(); ++i) folded[i] = nk[i] * nq[i];
            sink(c * block_bytes,
                 std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(folded.data()), folded.size() * 4U));
        }
    }

    void stream_engram_stack_f32(const Record& rec, const TensorChunkSink& sink) const {
        const std::uint64_t block_bytes = rec.rows * 4U;
        for (std::size_t i = 0; i < rec.sources.size(); ++i) {
            const auto vals = read_raw_tensor_f32(require_raw(rec.sources[i]));
            if (vals.size() != rec.rows) {
                throw std::runtime_error("hy4 pack source: engram stack length mismatch for " + rec.sources[i]);
            }
            sink(i * block_bytes,
                 std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(vals.data()), vals.size() * 4U));
        }
    }

    std::vector<std::filesystem::path> root_paths_;
    std::filesystem::path checkpoint_dir_;
    w::PackCheckpoint checkpoint_;
    hf::Hy4HfModelConfig hf_config_;
    std::string lm_prefix_;
    Config config_;
    std::vector<TensorDesc> tensors_;
    std::vector<Record> records_;
    std::unordered_map<std::string, std::size_t> index_;
    EngramTablesDesc engram_;
    bool has_lossy_transcode_ = false;
};

bool is_gguf_path(const std::filesystem::path& p) {
    return p.extension() == ".gguf";
}

}  // namespace

std::vector<std::uint8_t> TensorSource::read_tensor(std::string_view name) const {
    const auto* desc = find(name);
    if (!desc) throw std::out_of_range("hy4 tensor_source: tensor not found: " + std::string(name));
    std::vector<std::uint8_t> out(static_cast<std::size_t>(desc->byte_size));
    std::uint64_t written = 0U;
    stream_tensor(name, [&](std::uint64_t offset, std::span<const std::uint8_t> chunk) {
        if (offset > out.size() || chunk.size() > out.size() - offset) {
            throw std::runtime_error("hy4 tensor_source: streamed chunk out of range for " + std::string(name));
        }
        if (!chunk.empty()) std::memcpy(out.data() + offset, chunk.data(), chunk.size());
        written += chunk.size();
    });
    if (written != desc->byte_size) {
        throw std::runtime_error("hy4 tensor_source: incomplete stream for " + std::string(name));
    }
    return out;
}

std::vector<std::int64_t> compute_hy4_engram_multipliers(std::uint64_t engram_seed,
                                                         std::span<const std::uint32_t> engram_layers_0based,
                                                         std::uint32_t ngram_size,
                                                         std::uint64_t compressed_vocab_size) {
    if (ngram_size < 2U || compressed_vocab_size == 0ULL) {
        throw std::invalid_argument("hy4 engram multipliers: invalid ngram_size or compressed_vocab_size");
    }
    constexpr std::uint64_t kPrime1 = 10007ULL;
    constexpr std::uint64_t kMaxInt64 = 0x7FFF'FFFF'FFFF'FFFFULL;
    const std::uint64_t max_mult = kMaxInt64 / compressed_vocab_size;
    const std::uint64_t half_bound = std::max<std::uint64_t>(1ULL, max_mult / 2ULL);

    std::vector<std::int64_t> out;
    out.reserve(engram_layers_0based.size() * ngram_size);
    for (const std::uint32_t layer0 : engram_layers_0based) {
        const std::uint64_t layer_id_1based = static_cast<std::uint64_t>(layer0) + 1ULL;
        NumpyPcg64 rng(engram_seed + kPrime1 * layer_id_1based);
        for (std::uint32_t s = 0; s < ngram_size; ++s) {
            const std::uint64_t draw = rng.bounded(half_bound);
            out.push_back(static_cast<std::int64_t>(draw * 2ULL + 1ULL));
        }
    }
    return out;
}

Config load_hy4_hf_config(const std::filesystem::path& checkpoint_path) {
    w::PackCheckpoint checkpoint;
    if (const auto st = w::PackCheckpoint::open(checkpoint_path.string(), checkpoint); !st) {
        throw std::runtime_error("hy4 hf config: cannot open checkpoint " + checkpoint_path.string() + ": " + st.detail);
    }
    hf::Hy4HfModelConfig hf_cfg;
    std::string lm_prefix;
    return parse_hf_config_with_checkpoint(resolve_checkpoint_dir(checkpoint_path), checkpoint, hf_cfg, lm_prefix);
}

Config load_hy4_config(const std::filesystem::path& checkpoint_path) {
    if (!is_gguf_path(checkpoint_path)) {
        return load_hy4_hf_config(checkpoint_path);
    }
    return Config::from_gguf(checkpoint_path);
}

std::unique_ptr<TensorSource> open_gguf_tensor_source(std::span<const std::filesystem::path> parts) {
    return std::make_unique<GgufTensorSource>(parts);
}

std::unique_ptr<TensorSource> open_pack_tensor_source(const std::filesystem::path& checkpoint_path) {
    return std::make_unique<PackTensorSource>(checkpoint_path);
}

std::unique_ptr<TensorSource> open_hy4_tensor_source(std::span<const std::filesystem::path> parts) {
    if (parts.empty()) throw std::invalid_argument("hy4 tensor_source: no checkpoint path provided");
    if (parts.size() == 1U && !is_gguf_path(parts.front())) {
        return open_pack_tensor_source(parts.front());
    }
    return open_gguf_tensor_source(parts);
}

std::vector<ModelContentFile> hy4_model_content_files(std::span<const std::filesystem::path> parts) {
    namespace fs = std::filesystem;
    if (parts.empty()) {
        throw std::invalid_argument("hy4 model content files: no checkpoint path provided");
    }
    if (parts.size() == 1U && !is_gguf_path(parts.front())) {
        fs::path input = parts.front();
        std::error_code ec;
        if (fs::is_directory(input, ec)) {
            input /= "model.safetensors.index.json";
        }
        std::vector<ModelContentFile> files;
        if (input.extension() == ".json") {
            const fs::path dir = resolve_checkpoint_dir(input);
            const w::ConfinedDirectory directory(dir);
            const auto manifest = directory.open(input.filename());
            if (manifest->size() > w::kSafetensorsManifestMaxBytes) {
                throw std::runtime_error("hy4 model content files: safetensors manifest exceeds 64 MiB: " + input.string());
            }
            std::string json(static_cast<std::size_t>(manifest->size()), '\0');
            if (const auto st = manifest->read({0, json.size()}, std::as_writable_bytes(std::span(json))); !st) {
                throw std::runtime_error("hy4 model content files: cannot read manifest " + input.string() + ": " + st.detail);
            }
            const auto parsed = serve::parse_json_unique(json);
            const auto* weights = parsed.find("weight_map");
            if (!weights || !weights->is_object() || weights->as_object().empty()) {
                throw std::runtime_error("hy4 model content files: manifest has empty weight_map: " + input.string());
            }
            std::set<std::string> shards;
            for (const auto& pair : weights->as_object()) {
                if (!pair.second.is_string()) {
                    throw std::runtime_error("hy4 model content files: non-string shard entry in " + input.string());
                }
                const auto& name = pair.second.as_string();
                if (!w::safetensors_shard_name_ok(name)) {
                    throw std::runtime_error("hy4 model content files: invalid safetensors shard name: " + name);
                }
                shards.insert(name);
            }
            const std::string manifest_name = input.filename().generic_string();
            const fs::path config_path = dir / "config.json";
            if (manifest_name != "config.json" && fs::is_regular_file(config_path, ec)) {
                files.push_back({"config.json", config_path});
            }
            files.push_back({manifest_name, input});
            for (const auto& shard : shards) {
                // ConfinedDirectory::open validates existence and symlink confinement within dir.
                (void)directory.open(shard);
                files.push_back({shard, dir / shard});
            }
            std::sort(files.begin(), files.end(), [](const ModelContentFile& a, const ModelContentFile& b) {
                return a.logical_name < b.logical_name;
            });
            return files;
        }
        if (input.extension() == ".safetensors") {
            if (!fs::is_regular_file(input, ec)) {
                throw std::runtime_error("hy4 model content files: safetensors shard not found: " + input.string());
            }
            const fs::path dir = resolve_checkpoint_dir(input);
            const std::string shard_name = input.filename().generic_string();
            const fs::path config_path = dir / "config.json";
            if (shard_name != "config.json" && fs::is_regular_file(config_path, ec)) {
                files.push_back({"config.json", config_path});
            }
            files.push_back({shard_name, input});
            std::sort(files.begin(), files.end(), [](const ModelContentFile& a, const ModelContentFile& b) {
                return a.logical_name < b.logical_name;
            });
            return files;
        }
        if (!fs::is_regular_file(input, ec)) {
            throw std::runtime_error("hy4 model content files: unsupported or missing checkpoint path: " + input.string());
        }
        files.push_back({input.filename().generic_string(), input});
        return files;
    }

    std::vector<ModelContentFile> files;
    files.reserve(parts.size());
    for (std::size_t i = 0; i < parts.size(); ++i) {
        std::error_code ec;
        if (!fs::is_regular_file(parts[i], ec)) {
            throw std::runtime_error("hy4 model content files: checkpoint part is not a regular file: " + parts[i].string());
        }
        files.push_back({std::to_string(i), parts[i]});
    }
    return files;
}

std::uint64_t hy4_model_content_bytes(std::span<const std::filesystem::path> parts) {
    const auto files = hy4_model_content_files(parts);
    std::uint64_t total = 0U;
    for (const auto& f : files) {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(f.path, ec);
        if (ec) {
            throw std::runtime_error("hy4 model content bytes: cannot stat " + f.path.string() + ": " + ec.message());
        }
        total += static_cast<std::uint64_t>(sz);
    }
    return total;
}

}  // namespace strix::hy4
