// Hy4-flash DFly2 drafter host reference (contract: hy4_dfly_ref.hpp).
#include "hy4/ref/hy4_dfly_ref.hpp"

#include "ops/glu/glu.hpp"
#include "ops/norm/norm.hpp"

#include "strix/ds41_layer.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/weight/hy4_dfly_map.hpp"
#include "strix/weight/source.hpp"
#include "strix/weight_archive.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>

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

// y[r] = bf(W[r] . x) for every row of W [rows][x.size()], rows split over the host threads (order-free per row).
Vec linear(const Vec& w, std::span<const float> x, std::size_t rows) {
    const std::size_t cols = x.size();
    if (w.size() != rows * cols) throw std::invalid_argument("dfly ref: linear shape");
    Vec y(rows);
    const auto work = [&](std::size_t first, std::size_t last) {
        for (std::size_t r = first; r < last; ++r) y[r] = bf(dot(w.data() + r * cols, x.data(), cols));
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

class ShardWeights final : public Weights {
public:
    explicit ShardWeights(const std::filesystem::path& path) : file_(weights::read_safetensors(path)) {}
    const Vec& tensor(const std::string& name) override {
        if (const auto it = cache_.find(name); it != cache_.end()) return it->second;
        const std::string full = kPrefix + name;
        for (const auto& t : file_.tensors) {
            if (t.name != full) continue;
            if (t.dtype != "BF16") throw std::runtime_error("dfly shard: not BF16: " + full);
            Vec v(static_cast<std::size_t>(t.bytes / 2U));
            const auto* src = file_.storage->data() + t.offset;
            for (std::size_t i = 0; i < v.size(); ++i) {
                std::uint16_t lo = 0;
                std::memcpy(&lo, src + 2U * i, 2U);
                v[i] = numeric::bf16_bits::bf16_to_float(lo);
            }
            return cache_.emplace(name, std::move(v)).first->second;
        }
        throw std::runtime_error("dfly shard: missing tensor " + full);
    }
    Vec row(const std::string&, std::uint64_t) override { throw std::logic_error("dfly shard: row() unused"); }

private:
    weights::SafeFile file_;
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
    if (const auto* t = find_t("model.dfly_layers.0.self_attn.q_b_proj.weight");
        t && t->extents.size() == 2U && g.heads > 0U && t->extents[0] % g.heads == 0U) {
        const auto qk = static_cast<std::uint32_t>(t->extents[0] / g.heads);
        if (qk > g.rope) g.nope = qk - g.rope;
    }
    if (const auto* t = find_t("model.dfly_layers.0.self_attn.o_proj.weight");
        t && t->extents.size() == 2U && g.heads > 0U && t->extents[1] % g.heads == 0U)
        g.v_head = static_cast<std::uint32_t>(t->extents[1] / g.heads);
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
    for (std::size_t j = 0; j < R; ++j) {
        auto y = rms(x[j], w.tensor("final_norm.weight"), g.eps);
        out.final_rows.insert(out.final_rows.end(), y.begin(), y.end());
        if (!g.sample_from_anchor && j == 0) continue;
        const std::size_t slot = g.sample_from_anchor ? j : j - 1U;
        if (use_hidden_chain) {
            if (v.candidates > 0U) target.logits(y, base);
            const auto pe = target.embed(prev);
            const auto c = correction(g, w, pe, y);
            for (std::size_t i = 0; i < H; ++i) y[i] = bf(y[i] + c[i]);
        }
        Vec lc_lat;
        float lc_scale = 1.0F;
        std::uint32_t pick = 0;
        if (use_logit_chain) {
            target.logits(y, base);
            const auto pe = target.embed(prev);
            lc_lat = logit_correction_latent(g, w, pe, y);
            const float slot_s = w.tensor("logit_correction.slot_scale").at(slot);
            lc_scale = slot_s;
            const auto& out_w = w.tensor("logit_correction.out_proj.weight");
            if (out_w.size() != base.size() * g.lc_rank)
                throw std::invalid_argument("dfly ref: logit_correction.out_proj.weight vocab/rank mismatch");
            if (v.candidates > 0U && v.candidates < base.size()) {
                order.resize(base.size());
                for (std::uint32_t t = 0; t < order.size(); ++t) order[t] = t;
                const auto better = [&](std::uint32_t a, std::uint32_t b) { return base[a] > base[b] || (base[a] == base[b] && a < b); };
                std::partial_sort(order.begin(), order.begin() + v.candidates, order.end(), better);
                const auto score = [&](std::uint32_t t) {
                    const float d = bf(dot(out_w.data() + std::size_t{t} * g.lc_rank, lc_lat.data(), g.lc_rank));
                    return base[t] + slot_s * d;
                };
                pick = order[0];
                float best = score(pick);
                for (std::uint32_t k = 1; k < v.candidates; ++k) {
                    const auto t = order[k];
                    const float sc = score(t);
                    if (sc > best || (sc == best && t < pick)) {
                        pick = t;
                        best = sc;
                    }
                }
            } else {
                const auto delta = linear(out_w, lc_lat, base.size());
                logits.resize(base.size());
                for (std::size_t t = 0; t < base.size(); ++t) logits[t] = base[t] + slot_s * delta[t];
                pick = static_cast<std::uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            }
        } else {
            target.logits(y, logits);
            if (use_hidden_chain && v.candidates > 0U && v.candidates < base.size()) {
                // the N best uncorrected ids (value desc., lower id on ties), then the corrected argmax among them
                order.resize(base.size());
                for (std::uint32_t t = 0; t < order.size(); ++t) order[t] = t;
                const auto better = [&](std::uint32_t a, std::uint32_t b) { return base[a] > base[b] || (base[a] == base[b] && a < b); };
                std::partial_sort(order.begin(), order.begin() + v.candidates, order.end(), better);
                pick = order[0];
                for (std::uint32_t k = 1; k < v.candidates; ++k) {
                    const auto t = order[k];
                    if (logits[t] > logits[pick] || (logits[t] == logits[pick] && t < pick)) pick = t;
                }
            } else {
                pick = static_cast<std::uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            }
        }
        out.proposals.push_back(pick);
        if (g.confidence_with_lc) {
            Vec scaled_lc(g.lc_rank, 0.0F);
            if (!lc_lat.empty()) {
                for (std::size_t i = 0; i < g.lc_rank; ++i) scaled_lc[i] = bf(lc_scale * lc_lat[i]);
            }
            const auto conf_in = cat(y, scaled_lc);
            out.confidence.push_back(sigmoid(dot(cw.data(), conf_in.data(), conf_in.size()) + cb));
        } else {
            out.confidence.push_back(sigmoid(dot(cw.data(), y.data(), H) + cb));
        }
        prev = pick;
    }
    return out;
}

}  // namespace strix::hy4::dfly
