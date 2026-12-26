// Hy4-flash DFly2 drafter host reference (contract: hy4_dfly_ref.hpp).
#include "hy4/ref/hy4_dfly_ref.hpp"

#include "ops/glu/glu.hpp"
#include "ops/norm/norm.hpp"

#include "strix/ds41_layer.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/spec/block/block_chain.hpp"
#include "strix/weight/compressed_tensors.hpp"
#include "strix/weight/formats/fp8_block.hpp"
#include "strix/weight/formats/int4_g128.hpp"
#include "strix/weight/hy4_dfly_map.hpp"
#include "strix/weight/source.hpp"
#include "strix/weight_archive.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace strix::hy4::dfly {
namespace {

using Vec = std::vector<float>;
namespace glu = ops::glu;
namespace norm = ops::norm;
constexpr const char* kPrefix = "model.dfly_layers.";

float bf(float x) { return ds41::round_to_bf16(x); }
float sigmoid(float x) { return ds41::declared_sigmoid(x); }

float dot(const float* a, const float* b, std::size_t n) {
    float s = 0.0F;
    for (std::size_t i = 0; i < n; ++i) s = s + a[i] * b[i];
    return s;
}

// y[r] = bf(W[r] . x) (or unrounded FP32 when round_bf16 == false) for every row of W [rows][x.size()].
Vec linear_impl(const Vec& w, std::span<const float> x, std::size_t rows, bool round_bf16) {
    const std::size_t cols = x.size();
    if (w.size() != rows * cols) throw std::invalid_argument("dfly ref: linear shape");
    Vec y(rows);
    const auto work = [&](std::size_t first, std::size_t last) {
        for (std::size_t r = first; r < last; ++r) {
            const float d = dot(w.data() + r * cols, x.data(), cols);
            y[r] = round_bf16 ? bf(d) : d;
        }
    };
    const std::size_t threads = rows * cols >= (std::size_t{1} << 20) ? std::max(1U, std::thread::hardware_concurrency()) : 1U;
    if (threads == 1) {
        work(0, rows);
        return y;
    }
    std::vector<std::thread> pool;
    const std::size_t step = (rows + threads - 1) / threads;
    for (std::size_t first = 0; first < rows; first += step) pool.emplace_back(work, first, std::min(rows, first + step));
    for (auto& t : pool) t.join();
    return y;
}

Vec linear(const Vec& w, std::span<const float> x, std::size_t rows) { return linear_impl(w, x, rows, true); }
Vec linear_fp32(const Vec& w, std::span<const float> x, std::size_t rows) { return linear_impl(w, x, rows, false); }

// RMSNorm with the model's double rounding: bf(w * bf(x * r)).
Vec rms(std::span<const float> x, const Vec& w, float eps) {
    float ss = 0.0F;
    for (const float v : x) ss = ss + v * v;
    const float r = 1.0F / ds41::declared_sqrt(ss / static_cast<float>(x.size()) + eps);
    Vec y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) y[i] = norm::finish<norm::OutputForm::bf16_double>(x[i] * r, w[i], true);
    return y;
}

void rope(float* x, std::uint32_t dims, std::uint32_t pos, float theta) {  // interleaved pairs, BF16 table (oracle form)
    for (std::uint32_t i = 0; i < dims / 2U; ++i) {
        const float inv = 1.0F / std::pow(theta, static_cast<float>(2U * i) / static_cast<float>(dims));
        const float angle = static_cast<float>(pos) * inv;
        const float c = bf(static_cast<float>(std::cos(static_cast<double>(angle))));
        const float s = bf(static_cast<float>(std::sin(static_cast<double>(angle))));
        const float a = x[2U * i], b = x[2U * i + 1U];
        x[2U * i] = bf(a * c - b * s);
        x[2U * i + 1U] = bf(b * c + a * s);
    }
}

Vec cat(std::span<const float> a, std::span<const float> b) {
    Vec y(a.begin(), a.end());
    y.insert(y.end(), b.begin(), b.end());
    return y;
}

// hidden_correction: down(silu(gate z) * up z), z = cat(hidden_norm(h), embed_norm(e)) (the publisher's order).
Vec correction(const Geometry& g, Weights& w, std::span<const float> e, std::span<const float> h) {
    const auto z = cat(rms(h, w.tensor("hidden_correction.hidden_norm.weight"), g.eps),
                       rms(e, w.tensor("hidden_correction.embed_norm.weight"), g.eps));
    const auto gt = linear(w.tensor("hidden_correction.gate_proj.weight"), z, g.hidden);
    const auto up = linear(w.tensor("hidden_correction.up_proj.weight"), z, g.hidden);
    Vec m(g.hidden);
    for (std::size_t i = 0; i < m.size(); ++i) m[i] = glu::swiglu<glu::DeclaredExp, glu::Round::bf16>(gt[i], up[i], glu::no_clamp);
    return linear(w.tensor("hidden_correction.down_proj.weight"), m, g.hidden);
}

// logit_correction (DFly2 v4.1): low-rank latent r = down(silu(gate z) * up z), z = cat(hidden_norm(y), embed_norm(e)).
Vec logit_correction_latent(const Geometry& g, Weights& w, std::span<const float> e, std::span<const float> y) {
    const auto z = cat(rms(y, w.tensor("logit_correction.hidden_norm.weight"), g.eps),
                       rms(e, w.tensor("logit_correction.embed_norm.weight"), g.eps));
    const auto gt = linear(w.tensor("logit_correction.gate_proj.weight"), z, g.lc_ff);
    const auto up = linear(w.tensor("logit_correction.up_proj.weight"), z, g.lc_ff);
    Vec m(g.lc_ff);
    for (std::size_t i = 0; i < m.size(); ++i) m[i] = glu::swiglu<glu::DeclaredExp, glu::Round::bf16>(gt[i], up[i], glu::no_clamp);
    return linear(w.tensor("logit_correction.down_proj.weight"), m, g.lc_rank);
}

void fuse_slot(Vec& dst, std::span<const float> base, const Vec& eh, const Vec& gate, FusionForm form) {
    dst.resize(base.size());
    for (std::size_t i = 0; i < base.size(); ++i) {
        switch (form) {
        case FusionForm::eh: dst[i] = eh[i]; break;
        case FusionForm::e_plus_gate: dst[i] = bf(base[i] + bf(gate[i] * eh[i])); break;
        case FusionForm::sigmoid_mix: {
            const float s = sigmoid(gate[i]);
            dst[i] = bf(s * eh[i] + (1.0F - s) * base[i]);
            break;
        }
        }
    }
}

std::string layer(std::uint32_t i, const char* name) { return std::to_string(i) + "." + name; }

weight::CompressedScaleDtype parse_scale_dtype(std::string_view dtype) noexcept {
    if (dtype == "F32") return weight::CompressedScaleDtype::f32;
    if (dtype == "BF16") return weight::CompressedScaleDtype::bf16;
    if (dtype == "F16") return weight::CompressedScaleDtype::f16;
    return weight::CompressedScaleDtype::none;
}

bool is_fp8_e4m3_dtype(std::string_view dtype) noexcept {
    return dtype == "F8_E4M3" || dtype == "F8_E4M3FN";
}

class ShardWeights final : public Weights {
public:
    explicit ShardWeights(const std::filesystem::path& path) : file_(weights::read_safetensors(path)) {
        by_name_.reserve(file_.index.tensors.size());
        for (const auto& t : file_.index.tensors) by_name_.emplace(t.name, &t);
    }
    const Vec& tensor(const std::string& name) override {
        if (const auto it = cache_.find(name); it != cache_.end()) return it->second;
        const std::string full = kPrefix + name;
        const auto* direct = find(full);
        const bool is_weight_name = full.ends_with(".weight");
        const std::string module = is_weight_name ? full.substr(0, full.size() - 7U) : std::string{};
        const auto* packed = is_weight_name ? find(module + ".weight_packed") : nullptr;
        if (direct != nullptr && packed != nullptr)
            throw std::runtime_error("dfly shard: ambiguous weight and weight_packed for " + full);
        if (direct != nullptr) {
            return cache_.emplace(name, decode_direct(*direct, full)).first->second;
        }
        if (packed != nullptr) {
            return cache_.emplace(name, decode_int4(*packed, module, full)).first->second;
        }
        throw std::runtime_error("dfly shard: missing tensor " + full);
    }
    Vec row(const std::string&, std::uint64_t) override { throw std::logic_error("dfly shard: row() unused"); }
    bool pack_int4_g128(const std::string& name, std::vector<std::uint8_t>& out,
                        std::uint64_t& rows_out, std::uint64_t& cols_out) override {
        const std::string full = kPrefix + name;
        if (!full.ends_with(".weight")) return false;
        const std::string module = full.substr(0, full.size() - 7U);
        const auto* packed = find(module + ".weight_packed");
        if (packed == nullptr || find(full) != nullptr) return false;
        if (find(module + ".weight_g_idx") != nullptr || find(module + ".weight_zero_point") != nullptr) return false;
        if (packed->wire_dtype != "I32" || packed->extents.size() != 2U || packed->extents[0] == 0U ||
            packed->extents[1] == 0U)
            return false;
        const std::uint64_t rows = packed->extents[0];
        const std::uint64_t packed_cols = packed->extents[1];
        if (packed_cols > std::numeric_limits<std::uint64_t>::max() / weight::int4_g128::kPackFactor) return false;
        const std::uint64_t cols = packed_cols * weight::int4_g128::kPackFactor;
        if (cols % weight::int4_g128::kGroupSize != 0U) return false;
        weight::CompressedScaleKind scale_kind = weight::CompressedScaleKind::none;
        weight::CompressedScaleDtype scale_dtype = weight::CompressedScaleDtype::none;
        const auto* scale =
            resolve_scale(module + ".weight_scale", module + ".weight_scale_inv", full, scale_kind, scale_dtype);
        if (scale_kind != weight::CompressedScaleKind::weight_scale) return false;
        const std::uint64_t groups = cols / weight::int4_g128::kGroupSize;
        if (scale->extents.size() != 2U || scale->extents[0] != rows || scale->extents[1] != groups) return false;
        const std::size_t code_row_bytes = static_cast<std::size_t>(groups * weight::int4_g128::kCodeBytesPerGroup);
        const std::size_t scale_row_bytes =
            static_cast<std::size_t>(groups * weight::int4_g128::scale_dtype_bytes(scale_dtype));
        if (packed->payload.range.bytes != rows * code_row_bytes ||
            scale->payload.range.bytes != rows * scale_row_bytes)
            return false;
        if (packed->payload.range.offset > file_.storage->size() ||
            packed->payload.range.bytes > file_.storage->size() - packed->payload.range.offset ||
            scale->payload.range.offset > file_.storage->size() ||
            scale->payload.range.bytes > file_.storage->size() - scale->payload.range.offset)
            return false;
        const std::size_t dst_row_bytes = weight::int4_g128::row_block_bytes(static_cast<std::size_t>(cols));
        std::vector<std::uint8_t> packed_buf(static_cast<std::size_t>(rows) * dst_row_bytes);
        const auto* p_base = reinterpret_cast<const std::uint8_t*>(file_.storage->data() + packed->payload.range.offset);
        const auto* s_base = reinterpret_cast<const std::uint8_t*>(file_.storage->data() + scale->payload.range.offset);
        for (std::uint64_t r = 0; r < rows; ++r) {
            if (!weight::int4_g128::pack_row_blocks_from_wire(
                    std::span<const std::uint8_t>(p_base + r * code_row_bytes, code_row_bytes),
                    std::span<const std::uint8_t>(s_base + r * scale_row_bytes, scale_row_bytes), scale_dtype,
                    static_cast<std::size_t>(cols),
                    std::span<std::uint8_t>(packed_buf.data() + r * dst_row_bytes, dst_row_bytes))) {
                return false;
            }
        }
        out = std::move(packed_buf);
        rows_out = rows;
        cols_out = cols;
        return true;
    }

private:
    const weight::RawTensor* find(std::string_view name) const {
        const auto it = by_name_.find(name);
        return it == by_name_.end() ? nullptr : it->second;
    }

    const weight::RawTensor* resolve_scale(const std::string& direct_name,
                                           const std::string& inv_name,
                                           const std::string& ctx,
                                           weight::CompressedScaleKind& kind_out,
                                           weight::CompressedScaleDtype& dtype_out) const {
        const auto* s_direct = find(direct_name);
        const auto* s_inv = find(inv_name);
        if (s_direct != nullptr && s_inv != nullptr)
            throw std::runtime_error("dfly shard: ambiguous scale tensors (" + direct_name + " and " + inv_name + ")");
        const auto* chosen = s_direct != nullptr ? s_direct : s_inv;
        if (chosen == nullptr)
            throw std::runtime_error("dfly shard: missing scale tensor for " + ctx + " (" + direct_name + " or " + inv_name + ")");
        kind_out = s_direct != nullptr ? weight::CompressedScaleKind::weight_scale : weight::CompressedScaleKind::weight_scale_inv;
        dtype_out = parse_scale_dtype(chosen->wire_dtype);
        if (dtype_out == weight::CompressedScaleDtype::none)
            throw std::runtime_error("dfly shard: unsupported scale dtype " + chosen->wire_dtype + " for " + chosen->name);
        return chosen;
    }

    Vec decode_direct(const weight::RawTensor& t, const std::string& full) const {
        const std::uint64_t off = t.payload.range.offset;
        const std::uint64_t bytes = t.payload.range.bytes;
        if (off > file_.storage->size() || bytes > file_.storage->size() - off)
            throw std::runtime_error("dfly shard: payload out of range for " + full);
        const auto* src = file_.storage->data() + off;
        if (t.wire_dtype == "BF16") {
            if (bytes % 2U != 0U) throw std::runtime_error("dfly shard: odd BF16 byte size for " + full);
            Vec v(static_cast<std::size_t>(bytes / 2U));
            for (std::size_t i = 0; i < v.size(); ++i) {
                std::uint16_t lo = 0;
                std::memcpy(&lo, src + 2U * i, 2U);
                v[i] = numeric::bf16_bits::bf16_to_float(lo);
            }
            return v;
        }
        if (t.wire_dtype == "F32") {
            if (bytes % 4U != 0U) throw std::runtime_error("dfly shard: misaligned F32 byte size for " + full);
            Vec v(static_cast<std::size_t>(bytes / 4U));
            if (!v.empty()) std::memcpy(v.data(), src, static_cast<std::size_t>(bytes));
            return v;
        }
        if (t.wire_dtype == "F16") {
            if (bytes % 2U != 0U) throw std::runtime_error("dfly shard: odd F16 byte size for " + full);
            Vec v(static_cast<std::size_t>(bytes / 2U));
            for (std::size_t i = 0; i < v.size(); ++i)
                v[i] = weight::int4_g128::decode_scale(src + 2U * i, weight::int4_g128::ScaleDtype::f16);
            return v;
        }
        if (is_fp8_e4m3_dtype(t.wire_dtype)) {
            if (t.extents.size() != 2U || t.extents[0] == 0U || t.extents[1] == 0U)
                throw std::runtime_error("dfly shard: FP8 tensor must be non-empty rank 2: " + full);
            const std::uint64_t rows = t.extents[0];
            const std::uint64_t cols = t.extents[1];
            weight::CompressedScaleKind scale_kind = weight::CompressedScaleKind::none;
            weight::CompressedScaleDtype scale_dtype = weight::CompressedScaleDtype::none;
            const auto* scale = resolve_scale(full + "_scale", full + "_scale_inv", full, scale_kind, scale_dtype);
            using Block = weight::BlockScaledE4M3<128, 128, float>;
            const std::uint64_t s_rows = Block::scale_rows(static_cast<std::size_t>(rows));
            const std::uint64_t s_cols = Block::scale_columns(static_cast<std::size_t>(cols));
            if (scale->extents.size() != 2U || scale->extents[0] != s_rows || scale->extents[1] != s_cols)
                throw std::runtime_error("dfly shard: FP8 128x128 block scale shape mismatch for " + full);
            weight::CompressedFp8MatrixView view{};
            view.rows = static_cast<std::size_t>(rows);
            view.cols = static_cast<std::size_t>(cols);
            view.codes = t.payload;
            view.scales = scale->payload;
            view.scale_kind = scale_kind;
            view.scale_dtype = scale_dtype;
            view.weight_name = full;
            view.scale_name = scale->name;
            Vec v;
            if (const auto st = weight::decode_compressed_fp8_matrix(view, v); !st)
                throw std::runtime_error("dfly shard: FP8 decode failed for " + full + ": " + st.detail);
            return v;
        }
        throw std::runtime_error("dfly shard: unsupported dtype " + t.wire_dtype + " for " + full);
    }

    Vec decode_int4(const weight::RawTensor& packed, const std::string& module, const std::string& full) const {
        if (find(module + ".weight_g_idx") != nullptr)
            throw std::runtime_error("dfly shard: weight_g_idx (activation ordering) is unsupported: " + module);
        if (find(module + ".weight_zero_point") != nullptr)
            throw std::runtime_error("dfly shard: symmetric INT4 g128 forbids weight_zero_point: " + module);
        if (packed.wire_dtype != "I32" || packed.extents.size() != 2U || packed.extents[0] == 0U || packed.extents[1] == 0U)
            throw std::runtime_error("dfly shard: INT4 weight_packed must be non-empty rank-2 I32: " + packed.name);
        const std::uint64_t rows = packed.extents[0];
        const std::uint64_t packed_cols = packed.extents[1];
        if (packed_cols > std::numeric_limits<std::uint64_t>::max() / weight::int4_g128::kPackFactor)
            throw std::runtime_error("dfly shard: INT4 packed columns overflow: " + packed.name);
        const std::uint64_t cols = packed_cols * weight::int4_g128::kPackFactor;
        if (cols % weight::int4_g128::kGroupSize != 0U)
            throw std::runtime_error("dfly shard: INT4 g128 requires logical columns divisible by 128: " + packed.name);
        weight::CompressedScaleKind scale_kind = weight::CompressedScaleKind::none;
        weight::CompressedScaleDtype scale_dtype = weight::CompressedScaleDtype::none;
        const auto* scale =
            resolve_scale(module + ".weight_scale", module + ".weight_scale_inv", full, scale_kind, scale_dtype);
        if (scale->extents.size() != 2U || scale->extents[0] != rows ||
            scale->extents[1] != cols / weight::int4_g128::kGroupSize) {
            throw std::runtime_error("dfly shard: INT4 g128 scale shape mismatch for " + full);
        }
        const auto* shape = find(module + ".weight_shape");
        if (shape != nullptr) {
            if (shape->wire_dtype != "I64" || shape->extents.size() != 1U || shape->extents[0] != 2U ||
                shape->payload.range.bytes != 16U) {
                throw std::runtime_error("dfly shard: malformed I64[2] weight_shape for " + full);
            }
            std::array<weight::Byte, 16> raw{};
            if (const auto st = weight::read_slice(shape->payload, raw); !st)
                throw std::runtime_error("dfly shard: failed reading weight_shape for " + full + ": " + st.detail);
            std::int64_t dims[2]{};
            std::memcpy(dims, raw.data(), sizeof(dims));
            if (dims[0] < 0 || dims[1] < 0 || static_cast<std::uint64_t>(dims[0]) != rows ||
                static_cast<std::uint64_t>(dims[1]) != cols) {
                throw std::runtime_error("dfly shard: weight_shape disagrees with weight_packed for " + full);
            }
        }
        weight::CompressedInt4MatrixView view{};
        view.rows = static_cast<std::size_t>(rows);
        view.cols = static_cast<std::size_t>(cols);
        view.codes = packed.payload;
        view.scales = scale->payload;
        view.scale_kind = scale_kind;
        view.scale_dtype = scale_dtype;
        view.packed_name = packed.name;
        view.scale_name = scale->name;
        view.has_weight_shape = (shape != nullptr);
        Vec v;
        if (const auto st = weight::decode_compressed_int4_matrix(view, v); !st)
            throw std::runtime_error("dfly shard: INT4 g128 decode failed for " + full + ": " + st.detail);
        return v;
    }

    weights::SafeFile file_;
    std::unordered_map<std::string_view, const weight::RawTensor*> by_name_;
    std::map<std::string, Vec> cache_;
};

class SyntheticWeights final : public Weights {
public:
    SyntheticWeights(const Geometry& g, std::uint64_t seed) {
        std::mt19937_64 rng(seed);
        const auto add = [&](const std::string& name, std::size_t n, float scale) {
            std::uniform_real_distribution<float> u(-std::fabs(scale), std::fabs(scale));
            Vec v(n);
            for (auto& x : v) x = bf(scale < 0.0F ? 1.0F + 0.1F * u(rng) : u(rng));
            t_.emplace(name, std::move(v));
        };
        const std::size_t h = g.hidden, H = g.heads;
        for (std::uint32_t i = 0; i < g.layers; ++i) {
            add(layer(i, "input_layernorm.weight"), h, -0.1F);
            add(layer(i, "post_attention_layernorm.weight"), h, -0.1F);
            add(layer(i, "self_attn.q_a_proj.weight"), g.q_lora * h, 0.2F);
            add(layer(i, "self_attn.q_a_layernorm.weight"), g.q_lora, -0.1F);
            add(layer(i, "self_attn.q_b_proj.weight"), H * g.qk() * g.q_lora, 0.2F);
            add(layer(i, "self_attn.kv_a_proj_with_mqa.weight"), std::size_t{g.latent()} * h, 0.2F);
            add(layer(i, "self_attn.kv_a_layernorm.weight"), g.kv_lora, -0.1F);
            add(layer(i, "self_attn.kv_b_proj.weight"), H * (g.nope + g.v_head) * g.kv_lora, 0.2F);
            add(layer(i, "self_attn.learnable_sink_param"), H, 1.0F);
            add(layer(i, "self_attn.linear_gate.weight"), H * g.v_head * h, 0.2F);
            add(layer(i, "self_attn.o_proj.weight"), h * H * g.v_head, 0.2F);
            if (g.attn_post_proj_norm) add(layer(i, "self_attn.post_proj_norm.weight"), h, -0.1F);
            add(layer(i, "mlp.gate_proj.weight"), std::size_t{g.ff} * h, 0.2F);
            add(layer(i, "mlp.up_proj.weight"), std::size_t{g.ff} * h, 0.2F);
            add(layer(i, "mlp.down_proj.weight"), h * g.ff, 0.2F);
        }
        add("mtp_fusion.enorm.weight", h, -0.1F);
        add("mtp_fusion.hnorm.weight", h, -0.1F);
        add("mtp_fusion.eh_proj.weight", h * 2U * h, 0.2F);
        add("mtp_fusion.gate", h, 0.2F);
        if (g.fuse012) {
            add("mtp_fusion.gate1", h, 0.05F);
            add("mtp_fusion.gate2", h, 0.05F);
        }
        if (g.has_hidden_correction) {
            add("hidden_correction.embed_norm.weight", h, -0.1F);
            add("hidden_correction.hidden_norm.weight", h, -0.1F);
            add("hidden_correction.gate_proj.weight", h * 2U * h, 0.2F);
            add("hidden_correction.up_proj.weight", h * 2U * h, 0.2F);
            add("hidden_correction.down_proj.weight", h * h, 0.2F);
        }
        if (g.has_logit_correction) {
            const std::size_t lff = g.lc_ff, lr = g.lc_rank, v = g.vocab, ls = g.lc_slots;
            if (lff == 0U || lr == 0U || v == 0U || ls == 0U)
                throw std::invalid_argument("dfly synthetic: logit_correction requires nonzero lc_ff, lc_rank, lc_slots, vocab");
            add("logit_correction.embed_norm.weight", h, -0.1F);
            add("logit_correction.hidden_norm.weight", h, -0.1F);
            add("logit_correction.gate_proj.weight", lff * 2U * h, 0.2F);
            add("logit_correction.up_proj.weight", lff * 2U * h, 0.2F);
            add("logit_correction.down_proj.weight", lr * lff, 0.2F);
            add("logit_correction.out_proj.weight", v * lr, 0.2F);
            add("logit_correction.slot_scale", ls, -0.1F);
        }
        if (g.has_own_lm_head) {
            if (g.vocab == 0U) throw std::invalid_argument("dfly synthetic: has_own_lm_head requires nonzero vocab");
            add("lm_head.weight", std::size_t{g.vocab} * h, 0.2F);
        }
        add("confidence_head.proj.weight", g.confidence_width(), 0.2F);
        add("confidence_head.proj.bias", 1, 0.2F);
        add("final_norm.weight", h, -0.1F);
    }
    const Vec& tensor(const std::string& name) override {
        const auto it = t_.find(name);
        if (it == t_.end()) throw std::runtime_error("dfly synthetic: missing tensor " + name);
        return it->second;
    }
    Vec row(const std::string&, std::uint64_t) override { throw std::logic_error("dfly synthetic: row() unused"); }

private:
    std::map<std::string, Vec> t_;
};

}  // namespace

Geometry Geometry::official() { return Geometry{}; }

Geometry Geometry::official_v41() {
    Geometry g;
    g.block = 7;
    g.attn_causal = true;
    g.attn_post_proj_norm = true;
    g.fuse012 = true;
    g.sample_from_anchor = true;
    g.has_hidden_correction = false;
    g.has_logit_correction = true;
    g.lc_ff = 3072;
    g.lc_rank = 128;
    g.lc_slots = 7;
    g.confidence_with_lc = true;
    return g;
}

Geometry Geometry::tiny() {
    Geometry g;
    g.hidden = 32; g.heads = 2; g.q_lora = 16; g.kv_lora = 16; g.nope = 8; g.rope = 4; g.v_head = 8; g.ff = 24;
    g.layers = 2; g.block = 4; g.mask_id = 5; g.vocab = 16;
    return g;
}

Geometry Geometry::tiny_v41() {
    Geometry g = Geometry::tiny();
    g.block = 7;
    g.attn_causal = true;
    g.attn_post_proj_norm = true;
    g.fuse012 = true;
    g.sample_from_anchor = true;
    g.has_hidden_correction = false;
    g.has_logit_correction = true;
    g.lc_ff = 32;
    g.lc_rank = 8;
    g.lc_slots = 7;
    g.confidence_with_lc = true;
    return g;
}

Geometry Geometry::from_index(const weight::TensorIndex& index) {
    weight::tensor_map::Hy4DflyInspection info;
    std::string error;
    if (!weight::tensor_map::inspect_hy4_dfly2(index, info, error))
        throw std::runtime_error("dfly geometry: " + error);
    Geometry g = info.version == weight::tensor_map::Hy4DflyVersion::v4_1 ? Geometry::official_v41() : Geometry::official();
    g.layers = info.layers;
    g.hidden = info.hidden;
    if (info.ff != 0U) g.ff = info.ff;
    g.attn_post_proj_norm = info.attn_post_proj_norm;
    g.fuse012 = info.fuse012;
    g.has_hidden_correction = info.has_hidden_correction;
    g.has_logit_correction = info.has_logit_correction;
    g.lc_ff = info.lc_ff;
    g.lc_rank = info.lc_rank;
    g.lc_slots = info.lc_slots;
    if (info.vocab != 0U) g.vocab = info.vocab;
    g.confidence_with_lc = info.confidence_with_lc;
    g.has_own_lm_head = info.has_own_lm_head;
    g.block = info.block_size;
    // Derive per-layer MLA dimensions directly from layer 0 so custom / tiny shards round-trip accurately too.
    const auto find_t = [&](std::string_view name) -> const decltype(index.tensors)::value_type* {
        for (const auto& t : index.tensors)
            if (t.name == name) return &t;
        return nullptr;
    };
    if (const auto* t = find_t("model.dfly_layers.0.self_attn.learnable_sink_param"); t && t->extents.size() == 1U)
        g.heads = static_cast<std::uint32_t>(t->extents[0]);
    if (const auto* t = find_t("model.dfly_layers.0.self_attn.q_a_layernorm.weight"); t && t->extents.size() == 1U)
        g.q_lora = static_cast<std::uint32_t>(t->extents[0]);
    if (const auto* t = find_t("model.dfly_layers.0.self_attn.kv_a_layernorm.weight"); t && t->extents.size() == 1U)
        g.kv_lora = static_cast<std::uint32_t>(t->extents[0]);
    if (const auto* t = find_t("model.dfly_layers.0.self_attn.kv_a_proj_with_mqa.weight");
        t && t->extents.size() == 2U && t->extents[0] > g.kv_lora)
        g.rope = static_cast<std::uint32_t>(t->extents[0] - g.kv_lora);
    else if (const auto* tp = find_t("model.dfly_layers.0.self_attn.kv_a_proj_with_mqa.weight_packed");
             tp && tp->extents.size() == 2U && tp->extents[0] > g.kv_lora)
        g.rope = static_cast<std::uint32_t>(tp->extents[0] - g.kv_lora);
    if (const auto* t = find_t("model.dfly_layers.0.self_attn.q_b_proj.weight");
        t && t->extents.size() == 2U && g.heads > 0U && t->extents[0] % g.heads == 0U) {
        const auto qk = static_cast<std::uint32_t>(t->extents[0] / g.heads);
        if (qk > g.rope) g.nope = qk - g.rope;
    } else if (const auto* tp = find_t("model.dfly_layers.0.self_attn.q_b_proj.weight_packed");
               tp && tp->extents.size() == 2U && g.heads > 0U && tp->extents[0] % g.heads == 0U) {
        const auto qk = static_cast<std::uint32_t>(tp->extents[0] / g.heads);
        if (qk > g.rope) g.nope = qk - g.rope;
    }
    if (const auto* t = find_t("model.dfly_layers.0.self_attn.o_proj.weight");
        t && t->extents.size() == 2U && g.heads > 0U && t->extents[1] % g.heads == 0U)
        g.v_head = static_cast<std::uint32_t>(t->extents[1] / g.heads);
    else if (const auto* tp = find_t("model.dfly_layers.0.self_attn.o_proj.weight_packed");
             tp && tp->extents.size() == 2U && g.heads > 0U &&
             (tp->extents[1] * weight::int4_g128::kPackFactor) % g.heads == 0U)
        g.v_head = static_cast<std::uint32_t>((tp->extents[1] * weight::int4_g128::kPackFactor) / g.heads);
    return g;
}

Geometry Geometry::from_shard(const std::filesystem::path& shard) {
    std::shared_ptr<const weight::Source> src;
    if (const auto st = weight::open_source(shard.string(), src); !st)
        throw std::runtime_error("dfly shard open " + shard.string() + ": " + st.detail);
    weight::TensorIndex index;
    if (const auto st = weight::index_safetensors(src, index); !st)
        throw std::runtime_error("dfly shard index " + shard.string() + ": " + st.detail);
    return Geometry::from_index(index);
}

Geometry Geometry::from_config_json(const std::filesystem::path& config_path) {
    const auto root = weights::read_json(config_path);
    if (!root.is_object()) throw std::runtime_error("dfly config.json: root must be a JSON object");
    Geometry g = Geometry::official();
    const auto u32 = [](const serve::Json& obj, std::string_view key, std::uint32_t& dst) {
        if (const auto* v = obj.find(key); v && v->is_number()) dst = static_cast<std::uint32_t>(v->as_int());
    };
    const auto flag = [](const serve::Json& obj, std::string_view key, bool& dst) {
        if (const auto* v = obj.find(key); v && v->is_bool()) dst = v->as_bool();
    };
    if (const auto* tc = root.find("text_config"); tc && tc->is_object()) {
        u32(*tc, "hidden_size", g.hidden);
        u32(*tc, "vocab_size", g.vocab);
        u32(*tc, "num_attention_heads", g.heads);
        u32(*tc, "q_lora_rank", g.q_lora);
        u32(*tc, "kv_lora_rank", g.kv_lora);
        u32(*tc, "qk_nope_head_dim", g.nope);
        u32(*tc, "qk_rope_head_dim", g.rope);
        u32(*tc, "v_head_dim", g.v_head);
        if (const auto* v = tc->find("rms_norm_eps"); v && v->is_number()) g.eps = static_cast<float>(v->as_double());
    }
    u32(root, "dfly_num_hidden_layers", g.layers);
    u32(root, "dfly_intermediate_size", g.ff);
    std::uint32_t config_block = g.block;
    const bool has_dfly_block = root.find("dfly_block_size") != nullptr;
    u32(root, "dfly_block_size", config_block);
    u32(root, "dfly_mask_token_id", g.mask_id);
    u32(root, "dfly_target_index_topk", g.target_index_topk);
    if (const auto* v = root.find("dfly_rms_norm_eps"); v && v->is_number()) g.eps = static_cast<float>(v->as_double());
    if (const auto* sc = root.find("speculative_config"); sc && sc->is_object() && !has_dfly_block) {
        if (const auto* ns = sc->find("num_speculative_tokens"); ns && ns->is_number())
            config_block = static_cast<std::uint32_t>(ns->as_int()) + 1U;
    }
    if (const auto* kv = root.find("dfly_target_kv_layers"); kv && kv->is_array()) {
        g.target_kv_layers.clear();
        for (const auto& el : kv->as_array())
            if (el.is_number()) g.target_kv_layers.push_back(static_cast<std::uint32_t>(el.as_int()));
    }
    flag(root, "dfly_attn_causal", g.attn_causal);
    flag(root, "dfly_attn_post_proj_norm", g.attn_post_proj_norm);
    flag(root, "dfly_use_mtp_fuse012", g.fuse012);
    if (const auto* mf = root.find("dfly_mtp_fusion"); mf && mf->is_string()) {
        if (mf->as_string() == "fuse012") g.fuse012 = true;
        else if (mf->as_string() == "slot0") g.fuse012 = false;
    }
    flag(root, "dfly_sample_from_anchor", g.sample_from_anchor);
    g.block = g.sample_from_anchor && config_block > 1U ? config_block - 1U : config_block;
    flag(root, "dfly_enable_hidden_correction", g.has_hidden_correction);
    flag(root, "dfly_enable_logit_correction", g.has_logit_correction);
    if (g.has_logit_correction) {
        g.lc_ff = g.hidden;
        g.lc_rank = 128U;
        g.lc_slots = g.sample_from_anchor ? g.block : (g.block > 1U ? g.block - 1U : 0U);
        u32(root, "dfly_logit_correction_intermediate_size", g.lc_ff);
        u32(root, "dfly_logit_correction_rank", g.lc_rank);
        u32(root, "dfly_logit_correction_num_slots", g.lc_slots);
    }
    flag(root, "dfly_confidence_head_with_lc", g.confidence_with_lc);
    flag(root, "dfly_has_own_lm_head", g.has_own_lm_head);
    flag(root, "dfly_own_lm_head", g.has_own_lm_head);
    if (const auto* prov = root.find("dfly_lm_head_provenance"); prov && prov->is_object()) {
        if (const auto* src = prov->find("source"); src && src->is_string() && src->as_string() == "base")
            g.lm_head_from_base = true;
    }
    return g;
}

Variant parse_variant(const std::string& text) {
    Variant v;
    std::stringstream in(text);
    std::string item;
    while (std::getline(in, item, ',')) {
        if (item.empty()) continue;
        const auto eq = item.find('=');
        const std::string k = item.substr(0, eq), val = eq == std::string::npos ? std::string{} : item.substr(eq + 1);
        const auto bad = [&] { throw std::invalid_argument("dfly variant: " + item); };
        if (k == "h") v.hidden = val == "post" ? HiddenForm::post_norm : val == "pre" ? HiddenForm::pre_norm : (bad(), v.hidden);
        else if (k == "fus") v.fusion = val == "eh" ? FusionForm::eh : val == "e+g" ? FusionForm::e_plus_gate
                                       : val == "mix" ? FusionForm::sigmoid_mix : (bad(), v.fusion);
        else if (k == "hc") v.correction = val == "off" ? Correction::off : val == "h+" ? Correction::hidden_residual
                                           : val == "mask+" ? Correction::mask_residual : val == "slot0+" ? Correction::slot0_residual
                                           : val == "out+" ? Correction::output_residual
                                           : val == "chain" ? Correction::chain
                                           : val == "lc" ? Correction::logit_chain : (bad(), v.correction);
        else if (k == "mask") v.mask = val == "causal" ? Mask::causal : val == "bidir" ? Mask::bidirectional : (bad(), v.mask);
        else if (k == "cand") v.candidates = static_cast<std::uint32_t>(std::stoul(val));
        else bad();
    }
    return v;
}

std::unique_ptr<Weights> shard_weights(const std::filesystem::path& shard) { return std::make_unique<ShardWeights>(shard); }
std::unique_ptr<Weights> synthetic_weights(const Geometry& g, std::uint64_t seed) {
    return std::make_unique<SyntheticWeights>(g, seed);
}

Block draft(const Geometry& g, const Variant& v, Weights& w, Target& target, std::uint32_t anchor, std::uint32_t pos,
            std::span<const float> h_in, std::uint32_t rows) {
    const std::uint32_t min_rows = g.sample_from_anchor ? 1U : 2U;
    if (rows < min_rows || rows > g.block) throw std::invalid_argument("dfly ref: rows outside block");
    if (pos == 0U) throw std::invalid_argument("dfly ref: the anchor needs a previous target row");
    if (h_in.size() != g.hidden) throw std::invalid_argument("dfly ref: hidden size");
    const bool use_logit_chain =
        v.correction == Correction::logit_chain ||
        (v.correction == Correction::chain && !g.has_hidden_correction && g.has_logit_correction);
    const bool use_hidden_chain = v.correction == Correction::chain && !use_logit_chain;
    const bool needs_hc = use_hidden_chain || v.correction == Correction::hidden_residual ||
                          v.correction == Correction::mask_residual || v.correction == Correction::slot0_residual ||
                          v.correction == Correction::output_residual;
    if (needs_hc && !g.has_hidden_correction)
        throw std::invalid_argument("dfly ref: hidden_correction requested without hidden_correction weights");
    if (use_logit_chain && !g.has_logit_correction)
        throw std::invalid_argument("dfly ref: logit_correction requested without logit_correction weights");
    const std::uint32_t proposal_count = g.sample_from_anchor ? rows : rows - 1U;
    if (use_logit_chain && proposal_count > g.lc_slots)
        throw std::invalid_argument("dfly ref: rows exceed logit_correction slot count");
    const std::size_t H = g.hidden, R = rows, NH = g.heads, qk = g.qk(), kl = g.kv_lora, vd = g.v_head;
    Vec h(h_in.begin(), h_in.end());
    const auto e0s = target.embed(anchor);
    const Vec e0(e0s.begin(), e0s.end());
    const auto ems = target.embed(g.mask_id);
    const Vec em(ems.begin(), ems.end());
    if (v.correction == Correction::hidden_residual) {
        const auto c = correction(g, w, e0, h);
        for (std::size_t i = 0; i < H; ++i) h[i] = bf(h[i] + c[i]);
    }
    // slot-0 fusion (v4.0) or fuse012 (v4.1: slots 0, 1, 2 gated by mtp_fusion.gate / gate1 / gate2)
    const auto hn = rms(h, w.tensor("mtp_fusion.hnorm.weight"), g.eps);
    const auto& enorm = w.tensor("mtp_fusion.enorm.weight");
    const auto& eh_w = w.tensor("mtp_fusion.eh_proj.weight");
    const auto eh0 = linear(eh_w, cat(rms(e0, enorm, g.eps), hn), H);
    std::vector<Vec> x(R);
    fuse_slot(x[0], e0, eh0, w.tensor("mtp_fusion.gate"), v.fusion);
    if (v.correction == Correction::slot0_residual) {
        const auto c = correction(g, w, e0, h);
        for (std::size_t i = 0; i < H; ++i) x[0][i] = bf(x[0][i] + c[i]);
    }
    Vec fill = em;
    if (v.correction == Correction::mask_residual) {
        const auto c = correction(g, w, em, h);
        for (std::size_t i = 0; i < H; ++i) fill[i] = bf(em[i] + c[i]);
    }
    for (std::size_t j = 1; j < R; ++j) x[j] = fill;
    if (g.fuse012 && R > 1U) {
        fuse_slot(x[1], fill, eh0, w.tensor("mtp_fusion.gate1"), v.fusion);
        if (R > 2U) fuse_slot(x[2], fill, eh0, w.tensor("mtp_fusion.gate2"), v.fusion);
    }
    const float scale = 1.0F / ds41::declared_sqrt(static_cast<float>(qk));
    for (std::uint32_t i = 0; i < g.layers; ++i) {
        const auto& kvb = w.tensor(layer(i, "self_attn.kv_b_proj.weight"));  // [NH][nope + vd][kl]
        const auto& sinks = w.tensor(layer(i, "self_attn.learnable_sink_param"));
        // per row: query (absorbed: q_lat[head] = Wk[head]^T q_nope), roped query tail, gate, own latent row
        std::vector<Vec> qlat(R), qrot(R), gate(R), own(R);
        for (std::size_t j = 0; j < R; ++j) {
            const auto xn = rms(x[j], w.tensor(layer(i, "input_layernorm.weight")), g.eps);
            gate[j] = linear(w.tensor(layer(i, "self_attn.linear_gate.weight")), xn, NH * vd);
            const auto qa = rms(linear(w.tensor(layer(i, "self_attn.q_a_proj.weight")), xn, g.q_lora),
                                w.tensor(layer(i, "self_attn.q_a_layernorm.weight")), g.eps);
            auto q = linear(w.tensor(layer(i, "self_attn.q_b_proj.weight")), qa, NH * qk);
            const auto p = pos + static_cast<std::uint32_t>(j);
            qlat[j].assign(NH * kl, 0.0F);
            qrot[j].resize(NH * g.rope);
            for (std::size_t hd = 0; hd < NH; ++hd) {
                rope(q.data() + hd * qk + g.nope, g.rope, p, g.theta);
                std::copy_n(q.begin() + static_cast<std::ptrdiff_t>(hd * qk + g.nope), g.rope, qrot[j].begin() + static_cast<std::ptrdiff_t>(hd * g.rope));
                for (std::size_t k = 0; k < kl; ++k) {
                    float s = 0.0F;
                    for (std::size_t d = 0; d < g.nope; ++d) s = s + kvb[(hd * (g.nope + vd) + d) * kl + k] * q[hd * qk + d];
                    qlat[j][hd * kl + k] = s;
                }
            }
            auto ckv = linear(w.tensor(layer(i, "self_attn.kv_a_proj_with_mqa.weight")), xn, g.latent());
            own[j] = rms(std::span<const float>(ckv.data(), kl), w.tensor(layer(i, "self_attn.kv_a_layernorm.weight")), g.eps);
            rope(ckv.data() + kl, g.rope, p, g.theta);
            own[j].insert(own[j].end(), ckv.begin() + static_cast<std::ptrdiff_t>(kl), ckv.end());
        }
        // keys: target rows 0 .. pos-1, then block rows (causal: row j sees block rows <= j)
        std::vector<std::span<const float>> keys;
        for (std::uint32_t p = 0; p < pos; ++p) keys.push_back(target.latent(i, p));
        for (std::size_t j = 0; j < R; ++j) keys.emplace_back(own[j]);
        std::vector<Vec> nx(R);
        for (std::size_t j = 0; j < R; ++j) {
            const std::size_t visible = pos + (v.mask == Mask::causal ? j + 1U : R);
            Vec o(NH * vd);
            Vec s(visible);
            for (std::size_t hd = 0; hd < NH; ++hd) {
                float m = sinks[hd];
                for (std::size_t a = 0; a < visible; ++a) {
                    const auto k = keys[a];
                    s[a] = (dot(qlat[j].data() + hd * kl, k.data(), kl) + dot(qrot[j].data() + hd * g.rope, k.data() + kl, g.rope)) * scale;
                    m = std::max(m, s[a]);
                }
                float z = 0.0F;
                for (auto& e : s) { e = ds41::declared_exp(e - m); z = z + e; }
                z = z + ds41::declared_exp(sinks[hd] - m);
                Vec ol(kl, 0.0F);  // attention-weighted latent, then the own kv_b value rows
                for (std::size_t a = 0; a < visible; ++a) {
                    const float p = s[a] / z;
                    for (std::size_t k = 0; k < kl; ++k) ol[k] = ol[k] + p * keys[a][k];
                }
                for (std::size_t e = 0; e < vd; ++e) {
                    const float val = dot(kvb.data() + (hd * (g.nope + vd) + g.nope + e) * kl, ol.data(), kl);
                    o[hd * vd + e] = glu::sigmoid_gate<glu::DeclaredExp, glu::Round::bf16>(val, gate[j][hd * vd + e]);
                }
            }
            auto att = linear(w.tensor(layer(i, "self_attn.o_proj.weight")), o, H);
            if (g.attn_post_proj_norm) att = rms(att, w.tensor(layer(i, "self_attn.post_proj_norm.weight")), g.eps);
            nx[j].resize(H);
            for (std::size_t c = 0; c < H; ++c) nx[j][c] = bf(x[j][c] + att[c]);
            const auto xf = rms(nx[j], w.tensor(layer(i, "post_attention_layernorm.weight")), g.eps);
            const auto gt = linear(w.tensor(layer(i, "mlp.gate_proj.weight")), xf, g.ff);
            const auto up = linear(w.tensor(layer(i, "mlp.up_proj.weight")), xf, g.ff);
            Vec mm(g.ff);
            for (std::size_t c = 0; c < g.ff; ++c) mm[c] = glu::swiglu<glu::DeclaredExp, glu::Round::bf16>(gt[c], up[c], glu::no_clamp);
            const auto down = linear(w.tensor(layer(i, "mlp.down_proj.weight")), mm, H);
            for (std::size_t c = 0; c < H; ++c) nx[j][c] = bf(nx[j][c] + down[c]);
        }
        x = std::move(nx);
    }
    Block out;
    const auto& cw = w.tensor("confidence_head.proj.weight");
    const float cb = w.tensor("confidence_head.proj.bias").at(0);
    Vec logits;
    if (v.correction == Correction::output_residual) {
        for (std::size_t j = 0; j < R; ++j) {
            const auto c = correction(g, w, j == 0 ? e0 : em, x[j]);
            for (std::size_t i = 0; i < H; ++i) x[j][i] = bf(x[j][i] + c[i]);
        }
    }
    std::uint32_t prev = anchor;
    Vec base;
    std::vector<std::uint32_t> order;
    const Vec* own_lm_head = nullptr;
    if (g.has_own_lm_head) {
        if (g.vocab == 0U) throw std::invalid_argument("dfly ref: has_own_lm_head requires nonzero vocab");
        own_lm_head = &w.tensor("lm_head.weight");
        if (own_lm_head->size() != std::size_t{g.vocab} * H)
            throw std::invalid_argument("dfly ref: lm_head.weight vocab/hidden mismatch");
    }
    const auto compute_logits = [&](std::span<const float> y, Vec& out_logits) {
        if (own_lm_head != nullptr) out_logits = linear_fp32(*own_lm_head, y, g.vocab);
        else target.logits(y, out_logits);
    };
    for (std::size_t j = 0; j < R; ++j) {
        auto y = rms(x[j], w.tensor("final_norm.weight"), g.eps);
        out.final_rows.insert(out.final_rows.end(), y.begin(), y.end());
        if (!g.sample_from_anchor && j == 0) continue;
        const std::size_t slot = g.sample_from_anchor ? j : j - 1U;
        if (use_hidden_chain) {
            if (v.candidates > 0U) compute_logits(y, base);
            const auto pe = target.embed(prev);
            const auto c = correction(g, w, pe, y);
            for (std::size_t i = 0; i < H; ++i) y[i] = bf(y[i] + c[i]);
        }
        Vec lc_lat;
        float lc_scale = 1.0F;
        std::uint32_t pick = 0;
        if (use_logit_chain) {
            compute_logits(y, base);
            const auto pe = target.embed(prev);
            lc_lat = logit_correction_latent(g, w, pe, y);
            const float slot_s = w.tensor("logit_correction.slot_scale").at(slot);
            lc_scale = slot_s;
            const auto& out_w = w.tensor("logit_correction.out_proj.weight");
            if (out_w.size() != base.size() * g.lc_rank)
                throw std::invalid_argument("dfly ref: logit_correction.out_proj.weight vocab/rank mismatch");
            if (v.candidates > 0U && v.candidates < base.size()) {
                spec::block_chain::select_top_candidates(base, v.candidates, order);
                Vec cand_deltas(order.size());
                for (std::size_t q = 0; q < order.size(); ++q) {
                    const auto t = order[q];
                    cand_deltas[q] = dot(out_w.data() + std::size_t{t} * g.lc_rank, lc_lat.data(), g.lc_rank);
                }
                pick = spec::block_chain::pick_logit_corrected_candidate(order, base, cand_deltas, slot_s);
            } else {
                const auto delta = linear(out_w, lc_lat, base.size());
                logits.resize(base.size());
                for (std::size_t t = 0; t < base.size(); ++t) logits[t] = base[t] + slot_s * delta[t];
                pick = static_cast<std::uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            }
        } else {
            compute_logits(y, logits);
            if (use_hidden_chain && v.candidates > 0U && v.candidates < base.size()) {
                // the N best uncorrected ids (value desc., lower id on ties), then the corrected argmax among them
                spec::block_chain::select_top_candidates(base, v.candidates, order);
                Vec cand_scores(order.size());
                for (std::size_t q = 0; q < order.size(); ++q) cand_scores[q] = logits[order[q]];
                pick = spec::block_chain::pick_best_candidate(order, cand_scores);
            } else {
                pick = static_cast<std::uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            }
        }
        out.proposals.push_back(pick);
        if (g.confidence_with_lc) {
            Vec conf_in(H + g.lc_rank, 0.0F);
            if (!lc_lat.empty()) {
                spec::block_chain::concat_scaled_bf16(y, lc_lat, lc_scale, conf_in);
            } else {
                std::copy(y.begin(), y.end(), conf_in.begin());
            }
            out.confidence.push_back(spec::block_chain::confidence_probability(dot(cw.data(), conf_in.data(), conf_in.size()), cb));
        } else {
            out.confidence.push_back(spec::block_chain::confidence_probability(dot(cw.data(), y.data(), H), cb));
        }
        prev = pick;
    }
    return out;
}

}  // namespace strix::hy4::dfly
