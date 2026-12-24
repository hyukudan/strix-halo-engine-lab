// DFly2 v4.1 support tests: config/shard detection, BlockPolicy preset, BF16/Q8_0 packing (fuse012, logit_correction,
// LC-augmented confidence head, optional hidden_correction), and host reference forward (block=7 with sample_from_anchor,
// causal prefix, fuse012 anchor eh0 reuse, logit_correction chain + candidates, scaled confidence head). Optionally validates
// a real official DFly2 v4.1 safetensors shard header (read-only, zero weight load/mutation) when passed on argv[1] and
// config.json on argv[2].
#include "hy4/ref/hy4_dfly_pack.hpp"
#include "hy4/ref/hy4_dfly_ref.hpp"
#include "ops/glu/glu.hpp"
#include "ops/norm/norm.hpp"
#include "strix/ds41_layer.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/spec/block/block_parallel.hpp"
#include "strix/weight/formats/int4_g128.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include "strix/weight/hy4_dfly_map.hpp"
#include "strix/weight/source.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace dfly = strix::hy4::dfly;
namespace sp = strix::spec;
namespace tmap = strix::weight::tensor_map;
namespace w = strix::weight;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

float bf16_at(const dfly::PackTensor& t, std::size_t i) {
    std::uint16_t b = 0;
    std::memcpy(&b, t.bytes.data() + 2U * i, 2U);
    const std::uint32_t x = std::uint32_t{b} << 16U;
    float v = 0.0F;
    std::memcpy(&v, &x, 4U);
    return v;
}

class TinyTarget final : public dfly::Target {
public:
    TinyTarget(const dfly::Geometry& g, std::uint32_t positions, std::uint64_t seed)
        : g_(g), vocab_(g.vocab), positions_(positions) {
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<float> u(-1.0F, 1.0F);
        emb.resize(std::size_t{vocab_} * g.hidden);
        for (auto& x : emb) x = u(rng);
        head.resize(std::size_t{vocab_} * g.hidden);
        for (auto& x : head) x = u(rng);
        lat.resize(std::size_t{g.layers} * positions * g.latent());
        for (auto& x : lat) x = u(rng);
    }
    std::span<const float> embed(std::uint32_t token) override {
        if (token >= vocab_) throw std::out_of_range("tiny target: token");
        embedded.push_back(token);
        return {emb.data() + std::size_t{token} * g_.hidden, g_.hidden};
    }
    std::span<const float> latent(std::uint32_t layer, std::uint32_t pos) override {
        if (pos >= limit) throw std::out_of_range("tiny target: latent at or after anchor");
        return {lat.data() + (std::size_t{layer} * positions_ + pos) * g_.latent(), g_.latent()};
    }
    void logits(std::span<const float> y, std::vector<float>& out) override {
        ++logits_calls;
        out.assign(vocab_, 0.0F);
        for (std::size_t r = 0; r < vocab_; ++r)
            for (std::size_t i = 0; i < g_.hidden; ++i) out[r] += head[r * g_.hidden + i] * y[i];
    }
    std::vector<float> emb, head, lat;
    std::vector<std::uint32_t> embedded;
    std::uint32_t limit = 0;
    std::uint64_t logits_calls = 0;

private:
    dfly::Geometry g_;
    std::uint32_t vocab_ = 0, positions_ = 0;
};

bool same(const std::vector<float>& a, const std::vector<float>& b, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        if (a[i] != b[i]) return false;
    return true;
}

class OverrideWeights final : public strix::hy4::Weights {
public:
    explicit OverrideWeights(strix::hy4::Weights& base) : base_(base) {}
    void set(const std::string& name, std::vector<float> v) { overrides_[name] = std::move(v); }
    const std::vector<float>& tensor(const std::string& name) override {
        if (const auto it = overrides_.find(name); it != overrides_.end()) return it->second;
        return base_.tensor(name);
    }
    std::vector<float> row(const std::string& name, std::uint64_t r) override { return base_.row(name, r); }

private:
    strix::hy4::Weights& base_;
    std::map<std::string, std::vector<float>> overrides_;
};

float bf16_r(float x) { return strix::ds41::round_to_bf16(x); }

float dot_f32(const float* a, const float* b, std::size_t n) {
    float s = 0.0F;
    for (std::size_t i = 0; i < n; ++i) s = s + a[i] * b[i];
    return s;
}

std::vector<float> rms_bf16(std::span<const float> x, const std::vector<float>& w, float eps) {
    float ss = 0.0F;
    for (const float v : x) ss = ss + v * v;
    const float r = 1.0F / strix::ds41::declared_sqrt(ss / static_cast<float>(x.size()) + eps);
    std::vector<float> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
        y[i] = strix::ops::norm::finish<strix::ops::norm::OutputForm::bf16_double>(x[i] * r, w[i], true);
    return y;
}

std::vector<float> linear_bf16(const std::vector<float>& w, std::span<const float> x, std::size_t rows) {
    const std::size_t cols = x.size();
    std::vector<float> y(rows);
    for (std::size_t r = 0; r < rows; ++r) y[r] = bf16_r(dot_f32(w.data() + r * cols, x.data(), cols));
    return y;
}

std::vector<float> lc_latent_ref(const dfly::Geometry& g, strix::hy4::Weights& w, std::span<const float> e,
                                 std::span<const float> y) {
    auto z = rms_bf16(y, w.tensor("logit_correction.hidden_norm.weight"), g.eps);
    const auto en = rms_bf16(e, w.tensor("logit_correction.embed_norm.weight"), g.eps);
    z.insert(z.end(), en.begin(), en.end());
    const auto gt = linear_bf16(w.tensor("logit_correction.gate_proj.weight"), z, g.lc_ff);
    const auto up = linear_bf16(w.tensor("logit_correction.up_proj.weight"), z, g.lc_ff);
    std::vector<float> m(g.lc_ff);
    for (std::size_t i = 0; i < m.size(); ++i)
        m[i] = strix::ops::glu::swiglu<strix::ops::glu::DeclaredExp, strix::ops::glu::Round::bf16>(
            gt[i], up[i], strix::ops::glu::no_clamp);
    return linear_bf16(w.tensor("logit_correction.down_proj.weight"), m, g.lc_rank);
}

void policy_and_geometry_tests() {
    const auto p = sp::hy4_dfly2_v41();
    sp::validate(p);
    check(p.block == 7U && p.anchor_proposes && sp::max_drafts(p) == 7U &&
              sp::proposal_row(p, 0) == 0U && sp::proposal_row(p, 6) == 6U && sp::rows_needed(p, 0, 7) == 7U,
          "v4.1 policy block=7, anchor_proposes=true, max_drafts=7");
    check(p.mask == sp::BlockMask::causal && p.fusion == sp::Fusion::fuse012, "v4.1 causal + fuse012");
    check(!p.correction && p.logit_correction, "v4.1 logit_correction on, hidden_correction off");
    const auto cfg = sp::parallel_block_config(p, 2.5);
    check(cfg.chain && cfg.chain_max_k == 7U, "v4.1 parallel_block_config chain_max_k=7");

    const auto g40 = dfly::Geometry::official();
    const auto g41 = dfly::Geometry::official_v41();
    check(!g40.is_v41() && g40.block == 6U && !g40.fuse012 && !g40.sample_from_anchor &&
              g40.has_hidden_correction && !g40.has_logit_correction && g40.confidence_width() == 3072U,
          "v4.0 official geometry untouched");
    check(g41.is_v41() && g41.block == 7U && g41.attn_causal && g41.attn_post_proj_norm && g41.fuse012 &&
              g41.sample_from_anchor && !g41.has_hidden_correction && g41.has_logit_correction &&
              g41.lc_rank == 128U && g41.lc_ff == 3072U && g41.lc_slots == 7U && g41.confidence_with_lc &&
              g41.confidence_width() == 3200U,
          "v4.1 official geometry defaults");
}

void pack_v41_tests() {
    // 1. BF16 pack: fuse012 + logit_correction + LC confidence head, NO hidden_correction
    {
        const auto g = dfly::Geometry::tiny_v41();
        auto w = dfly::synthetic_weights(g, 19U);
        const auto p = dfly::build_pack(g, *w, 43U, dfly::PackFormat::bf16, true);
        check(p.block == 7U && p.fuse012 && p.sample_from_anchor && p.has_logit_correction &&
                  !p.has_hidden_correction && p.confidence_with_lc,
              "v4.1 pack metadata flags");
        // layers*16 + 6 (fusion: enorm, hnorm, eh_proj, gate0/1/2) + 1 (final_norm) + 7 (lc) + 2 (confidence)
        check(p.tensors.size() == std::size_t{g.layers} * 16U + 16U, "v4.1 pack tensor count with confidence");
        check(!p.has("dfly.hc_gate") && !p.has("dfly.hc_down"), "v4.1 pack omits hidden_correction when disabled");
        check(p.has("dfly.fusion_gate0") && p.has("dfly.fusion_gate1") && p.has("dfly.fusion_gate2"),
              "v4.1 fuse012 packs all 3 fusion gates");
        // Unfolded eh_proj in fuse012
        const auto& eh_ref = w->tensor("mtp_fusion.eh_proj.weight");
        const auto& eh_p = p.at("dfly.eh_proj");
        bool eh_exact = eh_p.dims == std::vector<std::uint64_t>{2U * g.hidden, g.hidden};
        for (std::size_t i = 0; i < eh_ref.size(); ++i) eh_exact = eh_exact && bf16_at(eh_p, i) == eh_ref[i];
        check(eh_exact, "v4.1 fuse012 packs unfolded eh_proj");
        // Logit correction tensors & GGUF dims
        check(p.at("dfly.lc_hnorm").dims == std::vector<std::uint64_t>{g.hidden}, "lc_hnorm dims");
        check(p.at("dfly.lc_enorm").dims == std::vector<std::uint64_t>{g.hidden}, "lc_enorm dims");
        check(p.at("dfly.lc_gate").dims == std::vector<std::uint64_t>{2U * g.hidden, g.lc_ff}, "lc_gate dims");
        check(p.at("dfly.lc_up").dims == std::vector<std::uint64_t>{2U * g.hidden, g.lc_ff}, "lc_up dims");
        check(p.at("dfly.lc_down").dims == std::vector<std::uint64_t>{g.lc_ff, g.lc_rank}, "lc_down dims");
        check(p.at("dfly.lc_out").dims == std::vector<std::uint64_t>{g.lc_rank, g.vocab}, "lc_out dims");
        check(p.at("dfly.lc_slot_scale").dims == std::vector<std::uint64_t>{g.lc_slots} &&
                  p.at("dfly.lc_slot_scale").ggml_type == dfly::kGgmlF32,
              "lc_slot_scale dims and F32");
        check(p.at("dfly.confidence.weight").dims == std::vector<std::uint64_t>{g.hidden + g.lc_rank, 1U},
              "v4.1 confidence head width = hidden + lc_rank");
    }

    // 2. Q8_0 pack with Q8-aligned v4.1 geometry + optional hidden_correction enabled alongside logit_correction
    {
        auto g = dfly::Geometry::tiny_v41();
        g.hidden = 64; g.heads = 2; g.q_lora = 32; g.kv_lora = 32; g.nope = 32; g.rope = 32; g.v_head = 32;
        g.ff = 96; g.layers = 1; g.vocab = 64; g.lc_ff = 64; g.lc_rank = 32; g.lc_slots = 7;
        g.has_hidden_correction = true;
        auto w = dfly::synthetic_weights(g, 23U);
        const auto p = dfly::build_pack(g, *w, 43U, dfly::PackFormat::q8_0, true);
        check(p.has_hidden_correction && p.has_logit_correction, "v4.1 + optional hidden_correction flags");
        check(p.has("dfly.hc_down") && p.has("dfly.lc_out"), "both hc and lc tensors packed");
        check(p.at("dfly.lc_out").ggml_type == dfly::kGgmlQ8_0 &&
                  p.at("dfly.lc_out").bytes.size() == std::size_t{g.vocab} * (g.lc_rank / 32U) * 34U,
              "lc_out Q8_0 byte size");
        check(p.at("dfly.confidence.weight").dims == std::vector<std::uint64_t>{96U, 1U}, "confidence width 64 + 32");
    }
}

void config_json_and_index_tests() {
    // Round-trip Geometry::from_index on a synthetic v4.1 safetensors header
    const auto m = tmap::hy4_dfly2_v41_model();
    std::string h = "{\"__metadata__\":{\"format\":\"pt\"}";
    std::uint64_t off = 0;
    for (const auto& e : tmap::hy4_dfly2_v41_table()) {
        const bool layered = e.layers != tmap::Layers::global;
        for (std::uint32_t l = 0; l < (layered ? m.blocks : 1U); ++l) {
            const std::string name = tmap::expand(e.name, layered ? std::int64_t(l) : -1);
            std::vector<std::uint64_t> sh;
            for (const auto& x : e.dims) {
                if (x.a == tmap::Sym::none) break;
                sh.insert(sh.begin(), m.resolve(x.a, l) * m.resolve(x.b, l));
            }
            std::string stext;
            std::uint64_t bytes = 2;
            for (const auto d : sh) {
                bytes *= d;
                stext += (stext.empty() ? "" : ",") + std::to_string(d);
            }
            h += ",\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[" + stext + "],\"data_offsets\":[" +
                 std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
            off += bytes;
        }
    }
    h += "}";
    // Build a header-only buffer with valid length prefix (index_safetensors validates data offsets against source size,
    // so test via Geometry::from_index on a tiny scaled-down shard buffer).
    tmap::Model sm = m;
    const auto set = [&](tmap::Sym s, std::uint64_t v) { sm.value[static_cast<std::size_t>(s)] = v; };
    set(tmap::Sym::hidden, 32); set(tmap::Sym::heads, 2); set(tmap::Sym::q_lora, 16); set(tmap::Sym::kv_lora, 16);
    set(tmap::Sym::kv_a, 20); set(tmap::Sym::qk_nope, 8); set(tmap::Sym::qk_head, 12); set(tmap::Sym::v_head, 8);
    set(tmap::Sym::kv_b_head, 16); set(tmap::Sym::dense_ff, 24); set(tmap::Sym::vocab, 16);
    set(tmap::Sym::lc_ff, 32); set(tmap::Sym::lc_rank, 8); set(tmap::Sym::lc_slots, 7); set(tmap::Sym::confidence_in, 40);
    sm.blocks = 2;
    sm.layer_class.assign(2, 1U << static_cast<std::uint32_t>(tmap::Layers::all));
    std::string shdr = "{\"__metadata__\":{\"format\":\"pt\"}";
    std::uint64_t soff = 0;
    for (const auto& e : tmap::hy4_dfly2_v41_table()) {
        const bool layered = e.layers != tmap::Layers::global;
        for (std::uint32_t l = 0; l < (layered ? sm.blocks : 1U); ++l) {
            const std::string name = tmap::expand(e.name, layered ? std::int64_t(l) : -1);
            std::vector<std::uint64_t> sh;
            for (const auto& x : e.dims) {
                if (x.a == tmap::Sym::none) break;
                sh.insert(sh.begin(), sm.resolve(x.a, l) * sm.resolve(x.b, l));
            }
            std::string stext;
            std::uint64_t bytes = 2;
            for (const auto d : sh) {
                bytes *= d;
                stext += (stext.empty() ? "" : ",") + std::to_string(d);
            }
            shdr += ",\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[" + stext + "],\"data_offsets\":[" +
                    std::to_string(soff) + "," + std::to_string(soff + bytes) + "]}";
            soff += bytes;
        }
    }
    shdr += "}";
    std::vector<w::Byte> file(8 + shdr.size() + soff, w::Byte{0});
    const std::uint64_t hlen = shdr.size();
    for (int i = 0; i < 8; ++i) file[std::size_t(i)] = w::Byte(std::uint8_t(hlen >> (8 * i)));
    std::memcpy(file.data() + 8, shdr.data(), shdr.size());
    w::TensorIndex idx;
    const auto st = w::index_safetensors(w::memory_source(file), idx);
    check(bool(st), "index synthetic v4.1 shard");
    const auto g = dfly::Geometry::from_index(idx);
    check(g.is_v41() && g.layers == 2U && g.hidden == 32U && g.heads == 2U && g.q_lora == 16U && g.kv_lora == 16U &&
              g.nope == 8U && g.rope == 4U && g.v_head == 8U && g.ff == 24U && g.block == 7U && g.fuse012 &&
              g.sample_from_anchor && !g.has_hidden_correction && g.has_logit_correction && g.lc_ff == 32U &&
              g.lc_rank == 8U && g.lc_slots == 7U && g.vocab == 16U && g.confidence_with_lc &&
              g.confidence_width() == 40U,
          "Geometry::from_index extracts all v4.1 dimensions and flags");

    // Round-trip Geometry::from_config_json on a temp v4.1 config.json (sample_from_anchor=true and false)
    const auto tmp = std::filesystem::temp_directory_path() / "strix_hy4_dfly_v41_test_config.json";
    {
        std::ofstream out(tmp);
        out << R"({
  "text_config": { "hidden_size": 3072, "vocab_size": 120832, "num_attention_heads": 32,
                   "q_lora_rank": 1024, "kv_lora_rank": 512, "qk_nope_head_dim": 192,
                   "qk_rope_head_dim": 64, "v_head_dim": 256, "rms_norm_eps": 1e-5 },
  "dfly_block_size": 8,
  "dfly_sample_from_anchor": true,
  "dfly_num_hidden_layers": 5,
  "dfly_intermediate_size": 9216,
  "dfly_mask_token_id": 120009,
  "dfly_attn_causal": true,
  "dfly_attn_post_proj_norm": true,
  "dfly_mtp_fusion": "fuse012",
  "dfly_use_mtp_fuse012": true,
  "dfly_enable_hidden_correction": false,
  "dfly_enable_logit_correction": true,
  "dfly_logit_correction_rank": 128,
  "dfly_logit_correction_intermediate_size": 3072,
  "dfly_logit_correction_num_slots": 7,
  "dfly_confidence_head_with_lc": true,
  "dfly_target_index_topk": 2048,
  "dfly_target_kv_layers": [25, 29, 33, 37, 41]
})";
    }
    const auto gc = dfly::Geometry::from_config_json(tmp);
    std::filesystem::remove(tmp);
    check(gc.is_v41() && gc.block == 7U && gc.sample_from_anchor && gc.attn_causal && gc.attn_post_proj_norm &&
              gc.fuse012 && !gc.has_hidden_correction && gc.has_logit_correction && gc.lc_rank == 128U &&
              gc.lc_ff == 3072U && gc.lc_slots == 7U && gc.confidence_with_lc && gc.confidence_width() == 3200U &&
              gc.target_kv_layers == std::vector<std::uint32_t>{25U, 29U, 33U, 37U, 41U},
          "Geometry::from_config_json parses v4.1 config with dfly_sample_from_anchor=true");

    {
        std::ofstream out(tmp);
        out << R"({
  "dfly_block_size": 8,
  "dfly_sample_from_anchor": false,
  "dfly_enable_logit_correction": true,
  "dfly_has_own_lm_head": true
})";
    }
    const auto gc_no_anchor = dfly::Geometry::from_config_json(tmp);
    std::filesystem::remove(tmp);
    check(!gc_no_anchor.sample_from_anchor && gc_no_anchor.block == 8U && gc_no_anchor.lc_slots == 7U &&
              gc_no_anchor.has_own_lm_head && !gc_no_anchor.lm_head_from_base,
          "Geometry::from_config_json keeps block=8 when dfly_sample_from_anchor=false and parses dfly_has_own_lm_head");

    {
        std::ofstream out(tmp);
        out << R"({
  "dfly_has_own_lm_head": true,
  "dfly_lm_head_provenance": {"source": "base", "algorithm": "rtn-v1", "mode": "fp8"}
})";
    }
    const auto gc_base_prov = dfly::Geometry::from_config_json(tmp);
    std::filesystem::remove(tmp);
    check(gc_base_prov.has_own_lm_head && gc_base_prov.lm_head_from_base,
          "Geometry::from_config_json parses dfly_lm_head_provenance.source == base");

    {
        std::ofstream out(tmp);
        out << R"({
  "dfly_has_own_lm_head": true,
  "dfly_own_lm_head": false
})";
    }
    const auto gc_own_false = dfly::Geometry::from_config_json(tmp);
    std::filesystem::remove(tmp);
    check(!gc_own_false.has_own_lm_head,
          "Geometry::from_config_json honors dfly_own_lm_head=false");
}

struct ShardTensorSpec {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint8_t> bytes;
};

void write_safetensors_file(const std::filesystem::path& path, const std::vector<ShardTensorSpec>& tensors) {
    std::string hdr = "{\"__metadata__\":{\"format\":\"pt\"}";
    std::uint64_t off = 0;
    for (const auto& t : tensors) {
        std::string sh;
        for (const auto d : t.shape) sh += (sh.empty() ? "" : ",") + std::to_string(d);
        hdr += ",\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + sh + "],\"data_offsets\":[" +
               std::to_string(off) + "," + std::to_string(off + t.bytes.size()) + "]}";
        off += t.bytes.size();
    }
    hdr += "}";
    const std::uint64_t hlen = hdr.size();
    std::uint8_t len_le[8]{};
    for (int i = 0; i < 8; ++i) len_le[i] = static_cast<std::uint8_t>(hlen >> (8 * i));
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write temp safetensors shard");
    out.write(reinterpret_cast<const char*>(len_le), 8);
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& t : tensors) {
        if (!t.bytes.empty())
            out.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
}

void quantized_shard_tests() {
    dfly::Geometry g = dfly::Geometry::tiny_v41();
    g.hidden = 128; g.heads = 2; g.q_lora = 128; g.kv_lora = 128; g.nope = 64; g.rope = 64; g.v_head = 64;
    g.ff = 128; g.layers = 1; g.vocab = 128; g.lc_ff = 128; g.lc_rank = 128; g.lc_slots = 7;
    g.has_own_lm_head = true;

    std::vector<ShardTensorSpec> specs;
    std::map<std::string, std::vector<float>> expected;
    std::mt19937_64 rng(77U);

    const auto add_bf16 = [&](const std::string& rel, std::vector<std::uint64_t> shape, float scale) {
        std::size_t n = 1;
        for (const auto d : shape) n *= static_cast<std::size_t>(d);
        std::uniform_real_distribution<float> u(-std::fabs(scale), std::fabs(scale));
        std::vector<float> ref(n);
        std::vector<std::uint8_t> bytes(n * 2U);
        for (std::size_t i = 0; i < n; ++i) {
            const float val = scale < 0.0F ? 1.0F + 0.1F * u(rng) : u(rng);
            const std::uint16_t b = strix::numeric::bf16_bits::float_to_bf16(val);
            std::memcpy(bytes.data() + 2U * i, &b, 2U);
            ref[i] = strix::numeric::bf16_bits::bf16_to_float(b);
        }
        expected[rel] = std::move(ref);
        specs.push_back({"model.dfly_layers." + rel, "BF16", std::move(shape), std::move(bytes)});
    };

    const auto add_fp8 = [&](const std::string& rel, std::uint64_t rows, std::uint64_t cols, bool use_inv_scale) {
        const std::size_t s_rows = static_cast<std::size_t>((rows + 127U) / 128U);
        const std::size_t s_cols = static_cast<std::size_t>((cols + 127U) / 128U);
        // Valid finite E4M3 codes (avoid 0x7F and 0xFF NaNs)
        constexpr std::uint8_t kCodes[] = {0x38, 0x3C, 0x40, 0xB8, 0xBC, 0xC0, 0x30, 0xB0};
        std::vector<std::uint8_t> code_bytes(static_cast<std::size_t>(rows * cols));
        for (std::size_t i = 0; i < code_bytes.size(); ++i) code_bytes[i] = kCodes[(i * 7U + rng()) % std::size(kCodes)];
        std::vector<std::uint8_t> scale_bytes(s_rows * s_cols * 2U);
        std::vector<float> scales(s_rows * s_cols);
        for (std::size_t i = 0; i < scales.size(); ++i) {
            const float s = 0.0625F * static_cast<float>(1U + (i % 5U));
            const std::uint16_t b = strix::numeric::bf16_bits::float_to_bf16(s);
            std::memcpy(scale_bytes.data() + 2U * i, &b, 2U);
            scales[i] = strix::numeric::bf16_bits::bf16_to_float(b);
        }
        std::vector<float> ref(static_cast<std::size_t>(rows * cols));
        for (std::size_t r = 0; r < rows; ++r)
            for (std::size_t c = 0; c < cols; ++c)
                ref[r * static_cast<std::size_t>(cols) + c] =
                    w::scalar_float::e4m3(code_bytes[r * static_cast<std::size_t>(cols) + c]) *
                    scales[(r / 128U) * s_cols + (c / 128U)];
        expected[rel] = std::move(ref);
        specs.push_back({"model.dfly_layers." + rel, "F8_E4M3", {rows, cols}, std::move(code_bytes)});
        specs.push_back({"model.dfly_layers." + rel + (use_inv_scale ? "_scale_inv" : "_scale"), "BF16",
                         {s_rows, s_cols}, std::move(scale_bytes)});
    };

    const auto add_int4 = [&](const std::string& mod_rel, std::uint64_t rows, std::uint64_t cols, bool use_inv_scale) {
        const std::size_t words_per_row = static_cast<std::size_t>(cols / w::int4_g128::kPackFactor);
        const std::size_t groups_per_row = static_cast<std::size_t>(cols / w::int4_g128::kGroupSize);
        std::vector<std::uint8_t> packed_bytes(static_cast<std::size_t>(rows) * words_per_row * 4U);
        std::vector<std::uint8_t> scale_bytes(static_cast<std::size_t>(rows) * groups_per_row * 2U);
        std::vector<float> ref(static_cast<std::size_t>(rows * cols));
        for (std::size_t r = 0; r < rows; ++r) {
            std::vector<float> row_scales(groups_per_row);
            for (std::size_t grp = 0; grp < groups_per_row; ++grp) {
                const float s = 0.03125F * static_cast<float>(1U + ((r + grp) % 7U));
                const std::uint16_t b = strix::numeric::bf16_bits::float_to_bf16(s);
                std::memcpy(scale_bytes.data() + (r * groups_per_row + grp) * 2U, &b, 2U);
                row_scales[grp] = strix::numeric::bf16_bits::bf16_to_float(b);
            }
            for (std::size_t wi = 0; wi < words_per_row; ++wi) {
                int q[8]{};
                for (unsigned j = 0; j < 8U; ++j) q[j] = static_cast<int>((r * 3U + wi * 5U + j) % 16U) - 8;
                const std::uint32_t word = w::int4_g128::pack_8_signed(q);
                w::int4_g128::write_u32_le(packed_bytes.data() + (r * words_per_row + wi) * 4U, word);
                for (unsigned j = 0; j < 8U; ++j) {
                    const std::size_t c = wi * 8U + j;
                    ref[r * static_cast<std::size_t>(cols) + c] =
                        static_cast<float>(q[j]) * row_scales[c / w::int4_g128::kGroupSize];
                }
            }
        }
        std::vector<std::uint8_t> shape_bytes(16U);
        const std::int64_t dims[2] = {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(cols)};
        std::memcpy(shape_bytes.data(), dims, 16U);
        expected[mod_rel + ".weight"] = std::move(ref);
        specs.push_back({"model.dfly_layers." + mod_rel + ".weight_packed", "I32",
                         {rows, words_per_row}, std::move(packed_bytes)});
        specs.push_back({"model.dfly_layers." + mod_rel + (use_inv_scale ? ".weight_scale_inv" : ".weight_scale"),
                         "BF16", {rows, groups_per_row}, std::move(scale_bytes)});
        specs.push_back({"model.dfly_layers." + mod_rel + ".weight_shape", "I64", {2U}, std::move(shape_bytes)});
    };

    // Layer 0: exact mixed BF16 + FP8 layout of Hy4.1-flash-INT4
    add_bf16("0.input_layernorm.weight", {g.hidden}, -0.1F);
    add_bf16("0.post_attention_layernorm.weight", {g.hidden}, -0.1F);
    add_bf16("0.self_attn.q_a_proj.weight", {g.q_lora, g.hidden}, 0.2F);
    add_bf16("0.self_attn.q_a_layernorm.weight", {g.q_lora}, -0.1F);
    add_fp8("0.self_attn.q_b_proj.weight", std::uint64_t{g.heads} * g.qk(), g.q_lora, false);
    add_bf16("0.self_attn.kv_a_proj_with_mqa.weight", {g.latent(), g.hidden}, 0.2F);
    add_bf16("0.self_attn.kv_a_layernorm.weight", {g.kv_lora}, -0.1F);
    add_bf16("0.self_attn.kv_b_proj.weight", {std::uint64_t{g.heads} * (g.nope + g.v_head), g.kv_lora}, 0.2F);
    add_bf16("0.self_attn.learnable_sink_param", {g.heads}, 1.0F);
    add_fp8("0.self_attn.linear_gate.weight", std::uint64_t{g.heads} * g.v_head, g.hidden, true);
    add_fp8("0.self_attn.o_proj.weight", g.hidden, std::uint64_t{g.heads} * g.v_head, false);
    add_bf16("0.self_attn.post_proj_norm.weight", {g.hidden}, -0.1F);
    add_fp8("0.mlp.gate_proj.weight", g.ff, g.hidden, false);
    add_fp8("0.mlp.up_proj.weight", g.ff, g.hidden, false);
    add_fp8("0.mlp.down_proj.weight", g.hidden, g.ff, false);
    // Globals: fusion, final_norm, confidence, FP8 lm_head, INT4 g128 logit_correction
    add_bf16("mtp_fusion.enorm.weight", {g.hidden}, -0.1F);
    add_bf16("mtp_fusion.hnorm.weight", {g.hidden}, -0.1F);
    add_bf16("mtp_fusion.eh_proj.weight", {g.hidden, 2U * g.hidden}, 0.2F);
    add_bf16("mtp_fusion.gate", {g.hidden}, 0.2F);
    add_bf16("mtp_fusion.gate1", {g.hidden}, 0.05F);
    add_bf16("mtp_fusion.gate2", {g.hidden}, 0.05F);
    add_bf16("final_norm.weight", {g.hidden}, -0.1F);
    add_bf16("confidence_head.proj.weight", {1U, g.confidence_width()}, 0.2F);
    add_bf16("confidence_head.proj.bias", {1U}, 0.2F);
    add_fp8("lm_head.weight", g.vocab, g.hidden, false);
    add_bf16("logit_correction.embed_norm.weight", {g.hidden}, -0.1F);
    add_bf16("logit_correction.hidden_norm.weight", {g.hidden}, -0.1F);
    add_int4("logit_correction.gate_proj", g.lc_ff, 2U * g.hidden, false);
    add_int4("logit_correction.up_proj", g.lc_ff, 2U * g.hidden, true);
    add_int4("logit_correction.down_proj", g.lc_rank, g.lc_ff, false);
    add_int4("logit_correction.out_proj", g.vocab, g.lc_rank, false);
    add_bf16("logit_correction.slot_scale", {g.lc_slots}, -0.1F);

    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto shard_path = tmp_dir / "strix_hy4_dfly_v41_quant_test.safetensors";
    write_safetensors_file(shard_path, specs);

    const auto gs = dfly::Geometry::from_shard(shard_path);
    check(gs.is_v41() && gs.layers == 1U && gs.hidden == 128U && gs.heads == 2U && gs.q_lora == 128U &&
              gs.kv_lora == 128U && gs.nope == 64U && gs.rope == 64U && gs.v_head == 64U && gs.ff == 128U &&
              gs.block == 7U && gs.fuse012 && gs.sample_from_anchor && !gs.has_hidden_correction &&
              gs.has_logit_correction && gs.lc_ff == 128U && gs.lc_rank == 128U && gs.lc_slots == 7U &&
              gs.vocab == 128U && gs.confidence_with_lc && gs.has_own_lm_head,
          "Geometry::from_shard detects quantized FP8 + INT4 g128 + own lm_head v4.1 shard");

    auto sw = dfly::shard_weights(shard_path);
    bool all_decoded_exact = true;
    for (const auto& [name, want] : expected) {
        const auto& got = sw->tensor(name);
        if (got.size() != want.size() || !same(got, want, want.size())) {
            all_decoded_exact = false;
            std::fprintf(stderr, "FAIL: quantized decode mismatch on %s\n", name.c_str());
        }
    }
    check(all_decoded_exact, "ShardWeights decodes BF16, FP8 128x128, and INT4 g128 tensors bit-identically");

    const auto pack_bf16 = dfly::build_pack(gs, *sw, 43U, dfly::PackFormat::bf16, true);
    check(pack_bf16.has_own_lm_head && pack_bf16.has("dfly.lm_head") &&
              pack_bf16.at("dfly.lm_head").ggml_type == dfly::kGgmlBf16 &&
              pack_bf16.at("dfly.lm_head").dims == std::vector<std::uint64_t>{128U, 128U},
          "build_pack(bf16) packs quantized shard including dfly.lm_head");
    const auto pack_q8 = dfly::build_pack(gs, *sw, 43U, dfly::PackFormat::q8_0, true);
    check(pack_q8.has_own_lm_head && pack_q8.has("dfly.lm_head") &&
              pack_q8.at("dfly.lm_head").ggml_type == dfly::kGgmlQ8_0 &&
              pack_q8.at("dfly.lm_head").dims == std::vector<std::uint64_t>{128U, 128U} &&
              pack_q8.at("dfly.lc_out").ggml_type == dfly::kGgmlQ8_0,
          "build_pack(q8_0) re-encodes FP8 + INT4 g128 + dfly.lm_head to Q8_0");

    const auto pack_int4_lc = dfly::build_pack(gs, *sw, 43U, dfly::PackFormat::q8_0, true, /*lc_out_native_int4=*/true);
    {
        const auto& lc = pack_int4_lc.at("dfly.lc_out");
        const std::size_t row_bytes = strix::weight::int4_g128::row_block_bytes(gs.lc_rank);
        bool ok = lc.ggml_type == dfly::kGgmlInt4G128 &&
                  lc.dims == std::vector<std::uint64_t>{gs.lc_rank, gs.vocab} &&
                  lc.bytes.size() == std::size_t{gs.vocab} * row_bytes;
        if (ok) {
            const auto& want = expected.at("logit_correction.out_proj.weight");
            std::vector<float> decoded(gs.lc_rank);
            for (std::uint32_t r = 0; r < gs.vocab && ok; ++r) {
                ok = strix::weight::int4_g128::decode_row_blocks(
                         std::span<const std::uint8_t>(lc.bytes.data() + std::size_t{r} * row_bytes, row_bytes),
                         gs.lc_rank, decoded) &&
                     std::memcmp(decoded.data(), want.data() + std::size_t{r} * gs.lc_rank,
                                 std::size_t{gs.lc_rank} * sizeof(float)) == 0;
            }
        }
        check(ok, "build_pack(q8_0, lc_out_native_int4=true) preserves bit-exact 68B/g int4_g128 dfly.lc_out");
    }

    // Host reference draft() uses shard's own lm_head instead of target.logits()
    auto gs_draft = gs;
    gs_draft.mask_id = 5U;  // within synthetic vocab=128 (from_shard defaults mask_id to official 120009)
    TinyTarget t(gs_draft, 8, 91U);
    t.limit = 4;
    std::vector<float> h(gs_draft.hidden, 0.25F);
    const auto b_own = dfly::draft(gs_draft, dfly::Variant{}, *sw, t, 3U, 4U, h, gs_draft.block);
    check(t.logits_calls == 0U && b_own.proposals.size() == 7U, "draft() with own lm_head skips target.logits()");
    auto g_ext = gs_draft;
    g_ext.has_own_lm_head = false;
    t.head = sw->tensor("lm_head.weight");
    const auto b_ext = dfly::draft(g_ext, dfly::Variant{}, *sw, t, 3U, 4U, h, g_ext.block);
    check(t.logits_calls == 7U && b_ext.proposals == b_own.proposals &&
              same(b_ext.confidence, b_own.confidence, b_own.confidence.size()),
          "draft() with own lm_head matches Target::logits using identical head bitwise");

    // Fail-closed malformed quantized shards
    const auto expect_throw = [&](const std::vector<ShardTensorSpec>& bad_specs, const std::string& tensor_name,
                                  const char* label) {
        const auto bad_path = tmp_dir / "strix_hy4_dfly_v41_bad_quant.safetensors";
        write_safetensors_file(bad_path, bad_specs);
        bool threw = false;
        try {
            auto bw = dfly::shard_weights(bad_path);
            (void)bw->tensor(tensor_name);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        std::filesystem::remove(bad_path);
        check(threw, label);
    };
    // 1. Missing FP8 scale
    expect_throw({{"model.dfly_layers.lm_head.weight", "F8_E4M3", {128U, 128U}, std::vector<std::uint8_t>(128U * 128U, 0x38)}},
                 "lm_head.weight", "FP8 missing weight_scale refused");
    // 2. Ambiguous FP8 dual scale
    expect_throw({{"model.dfly_layers.lm_head.weight", "F8_E4M3", {128U, 128U}, std::vector<std::uint8_t>(128U * 128U, 0x38)},
                  {"model.dfly_layers.lm_head.weight_scale", "BF16", {1U, 1U}, {0x00, 0x3F}},
                  {"model.dfly_layers.lm_head.weight_scale_inv", "BF16", {1U, 1U}, {0x00, 0x3F}}},
                 "lm_head.weight", "FP8 dual scale refused");
    // 3. FP8 NaN code (0x7F)
    expect_throw({{"model.dfly_layers.lm_head.weight", "F8_E4M3", {128U, 128U}, std::vector<std::uint8_t>(128U * 128U, 0x7F)},
                  {"model.dfly_layers.lm_head.weight_scale", "BF16", {1U, 1U}, {0x80, 0x3F}}},
                 "lm_head.weight", "FP8 NaN code refused");
    // 4. INT4 mismatched weight_shape
    {
        std::vector<std::uint8_t> bad_shape(16U);
        const std::int64_t wrong[2] = {2, 256};
        std::memcpy(bad_shape.data(), wrong, 16U);
        expect_throw({{"model.dfly_layers.logit_correction.down_proj.weight_packed", "I32", {2U, 16U},
                       std::vector<std::uint8_t>(2U * 16U * 4U, 0x88)},
                      {"model.dfly_layers.logit_correction.down_proj.weight_scale", "BF16", {2U, 1U}, {0x80, 0x3F, 0x80, 0x3F}},
                      {"model.dfly_layers.logit_correction.down_proj.weight_shape", "I64", {2U}, bad_shape}},
                     "logit_correction.down_proj.weight", "INT4 mismatched weight_shape refused");
    }
    // 5. INT4 weight_zero_point forbidden
    expect_throw({{"model.dfly_layers.logit_correction.down_proj.weight_packed", "I32", {2U, 16U},
                   std::vector<std::uint8_t>(2U * 16U * 4U, 0x88)},
                  {"model.dfly_layers.logit_correction.down_proj.weight_scale", "BF16", {2U, 1U}, {0x80, 0x3F, 0x80, 0x3F}},
                  {"model.dfly_layers.logit_correction.down_proj.weight_zero_point", "I32", {2U, 1U},
                   std::vector<std::uint8_t>(8U, 0)}},
                 "logit_correction.down_proj.weight", "INT4 weight_zero_point refused");

    sw.reset();
    std::filesystem::remove(shard_path);
}

void ref_v41_tests() {
    const auto g = dfly::Geometry::tiny_v41();
    auto w = dfly::synthetic_weights(g, 31U);
    TinyTarget t(g, 12, 41U);
    std::vector<float> h(g.hidden);
    for (std::size_t i = 0; i < h.size(); ++i) h[i] = std::cos(static_cast<float>(i));
    const std::uint32_t pos = 6;
    t.limit = pos;

    // Default Variant{} auto-routes to logit_correction chain; sample_from_anchor runs 7 rows and proposes from j=0..6
    t.embedded.clear();
    const auto full = dfly::draft(g, dfly::Variant{}, *w, t, 3U, pos, h, g.block);
    check(full.proposals.size() == 7U && full.confidence.size() == 7U, "v4.1 block=7 sample_from_anchor yields 7 proposals & confidences");
    check(full.final_rows.size() == std::size_t{7U} * g.hidden, "v4.1 final_rows = 7 * hidden");
    bool range_ok = true;
    for (const auto c : full.confidence) range_ok = range_ok && c > 0.0F && c < 1.0F;
    check(range_ok, "v4.1 confidences in (0, 1)");
    std::vector<std::uint32_t> want_emb{3U, g.mask_id, 3U};
    for (std::size_t j = 0; j + 1U < full.proposals.size(); ++j) want_emb.push_back(full.proposals[j]);
    check(t.embedded == want_emb, "v4.1 logit_correction chain embeds anchor then prev picks in order");

    // Explicit hc=lc matches default auto-route bitwise
    const auto explicit_lc = dfly::draft(g, dfly::parse_variant("hc=lc"), *w, t, 3U, pos, h, g.block);
    check(explicit_lc.proposals == full.proposals && same(explicit_lc.final_rows, full.final_rows, full.final_rows.size()) &&
              same(explicit_lc.confidence, full.confidence, full.confidence.size()),
          "hc=lc matches default v4.1 route bitwise");

    // sample_from_anchor: rows=1 proposes from row 0 (j=0) and matches full[0]; rows=8 exceeds block=7/lc_slots=7
    const auto single = dfly::draft(g, dfly::parse_variant("hc=lc"), *w, t, 3U, pos, h, 1U);
    check(single.final_rows.size() == g.hidden && single.proposals.size() == 1U && single.confidence.size() == 1U &&
              single.proposals[0] == full.proposals[0] && single.confidence[0] == full.confidence[0] &&
              same(single.final_rows, full.final_rows, g.hidden),
          "sample_from_anchor rows=1 proposes from anchor row 0");
    bool threw_over = false;
    try { (void)dfly::draft(g, dfly::parse_variant("hc=lc"), *w, t, 3U, pos, h, 8U); }
    catch (const std::invalid_argument&) { threw_over = true; }
    check(threw_over, "sample_from_anchor refuses rows=8 (> block=7 / lc_slots=7)");

    // Causal prefix: shorter block (4 rows) is a bitwise prefix of 7-row block (4 proposals: j=0..3)
    const auto short4 = dfly::draft(g, dfly::parse_variant("hc=lc"), *w, t, 3U, pos, h, 4U);
    check(same(short4.final_rows, full.final_rows, short4.final_rows.size()), "v4.1 causal prefix final_rows");
    check(short4.proposals.size() == 4U && short4.proposals[0] == full.proposals[0] &&
              short4.proposals[1] == full.proposals[1] && short4.proposals[2] == full.proposals[2] &&
              short4.proposals[3] == full.proposals[3],
          "v4.1 causal prefix proposals");

    // Verify hc=off proposal 0 comes from final_rows[0] (anchor row), and sample_from_anchor=false shifts to row 1
    const auto off = dfly::draft(g, dfly::parse_variant("hc=off"), *w, t, 3U, pos, h, g.block);
    check(same(off.final_rows, full.final_rows, off.final_rows.size()), "logit_correction leaves trunk final_rows untouched");
    {
        std::vector<float> row0_logits;
        t.logits(std::span<const float>(off.final_rows.data(), g.hidden), row0_logits);
        const auto row0_argmax = static_cast<std::uint32_t>(
            std::max_element(row0_logits.begin(), row0_logits.end()) - row0_logits.begin());
        check(off.proposals[0] == row0_argmax, "sample_from_anchor=true proposes slot 0 from row 0");
    }
    {
        auto g_shift = g;
        g_shift.sample_from_anchor = false;
        g_shift.block = 8U;
        const auto shifted = dfly::draft(g_shift, dfly::parse_variant("hc=off"), *w, t, 3U, pos, h, 7U);
        check(shifted.proposals.size() == 6U && shifted.proposals[0] == off.proposals[1],
              "sample_from_anchor=false skips row 0 and proposes from row 1");
        bool threw_one = false;
        try { (void)dfly::draft(g_shift, dfly::parse_variant("hc=off"), *w, t, 3U, pos, h, 1U); }
        catch (const std::invalid_argument&) { threw_one = true; }
        check(threw_one, "sample_from_anchor=false refuses rows=1");
    }

    // Non-tautological candidate rescoring checks (strictly < vocab=16 so the candidate branch actually runs)
    const auto cand1 = dfly::draft(g, dfly::parse_variant("hc=lc,cand=1"), *w, t, 3U, pos, h, g.block);
    check(cand1.proposals == off.proposals, "hc=lc,cand=1 matches uncorrected argmax");
    for (const std::uint32_t k_cand : {4U, 15U}) {
        const auto cand_run = dfly::draft(g, dfly::parse_variant("hc=lc,cand=" + std::to_string(k_cand)),
                                          *w, t, 3U, pos, h, g.block);
        // Independently recompute top-k_cand rescoring from off.final_rows
        std::vector<std::uint32_t> expected;
        std::uint32_t prev = 3U;
        const auto& slots = w->tensor("logit_correction.slot_scale");
        const auto& out_w = w->tensor("logit_correction.out_proj.weight");
        for (std::size_t j = 0; j < g.block; ++j) {
            std::span<const float> y(off.final_rows.data() + j * g.hidden, g.hidden);
            std::vector<float> base;
            t.logits(y, base);
            const auto lc = lc_latent_ref(g, *w, t.embed(prev), y);
            const float slot_s = slots.at(j);
            std::vector<std::uint32_t> order(base.size());
            for (std::uint32_t id = 0; id < order.size(); ++id) order[id] = id;
            std::partial_sort(order.begin(), order.begin() + k_cand, order.end(),
                              [&](std::uint32_t a, std::uint32_t b) { return base[a] > base[b] || (base[a] == base[b] && a < b); });
            auto score = [&](std::uint32_t id) {
                return base[id] + slot_s * bf16_r(dot_f32(out_w.data() + std::size_t{id} * g.lc_rank, lc.data(), g.lc_rank));
            };
            std::uint32_t pick = order[0];
            float best = score(pick);
            for (std::uint32_t k = 1; k < k_cand; ++k) {
                const float sc = score(order[k]);
                if (sc > best || (sc == best && order[k] < pick)) {
                    pick = order[k];
                    best = sc;
                }
            }
            expected.push_back(pick);
            prev = pick;
        }
        check(cand_run.proposals == expected,
              "hc=lc,cand=" + std::to_string(k_cand) + " matches exact top-K candidate rescoring");
    }

    // Confidence head receives slot_scale[j] * lc_lat (NOT unscaled lc_lat)
    {
        OverrideWeights ow(*w);
        ow.set("logit_correction.slot_scale", std::vector<float>(g.lc_slots, 0.0F));
        const auto zero_s = dfly::draft(g, dfly::parse_variant("hc=lc"), ow, t, 3U, pos, h, g.block);
        check(same(zero_s.confidence, off.confidence, off.confidence.size()),
              "confidence_head with slot_scale=0 matches hc=off (zero LC contribution)");

        // Zero out_proj so y and proposals are invariant to slot_scale, then compare slot_scale=1 vs varied scales
        ow.set("logit_correction.out_proj.weight", std::vector<float>(std::size_t{g.vocab} * g.lc_rank, 0.0F));
        ow.set("logit_correction.slot_scale", std::vector<float>(g.lc_slots, 1.0F));
        const auto unit_s = dfly::draft(g, dfly::parse_variant("hc=lc"), ow, t, 3U, pos, h, g.block);

        const std::vector<float> custom_scales{2.0F, 0.5F, 4.0F, 0.25F, 1.5F, 0.75F, 3.0F};
        ow.set("logit_correction.slot_scale", custom_scales);
        const auto scaled_s = dfly::draft(g, dfly::parse_variant("hc=lc"), ow, t, 3U, pos, h, g.block);
        check(scaled_s.proposals == unit_s.proposals, "zero out_proj keeps proposals invariant to slot_scale");
        bool all_scaled_differ = true;
        for (std::size_t j = 0; j < g.block; ++j)
            all_scaled_differ = all_scaled_differ && scaled_s.confidence[j] != unit_s.confidence[j];
        check(all_scaled_differ, "confidence_head scales lc_lat by slot_scale[j] on every slot");

        // Exact bitwise check of slot 0 confidence with scaled lc_lat
        const std::span<const float> y0(scaled_s.final_rows.data(), g.hidden);
        const auto lc0 = lc_latent_ref(g, ow, t.embed(3U), y0);
        std::vector<float> conf_in(y0.begin(), y0.end());
        for (const float v : lc0) conf_in.push_back(bf16_r(custom_scales[0] * v));
        const auto& cw = ow.tensor("confidence_head.proj.weight");
        const float cb = ow.tensor("confidence_head.proj.bias").at(0);
        const float expected_c0 = strix::ds41::declared_sigmoid(dot_f32(cw.data(), conf_in.data(), conf_in.size()) + cb);
        check(scaled_s.confidence[0] == expected_c0, "confidence_head[0] matches sigmoid(cw . [y0, slot_scale[0]*lc0] + cb)");
    }

    // fuse012 reuses anchor's eh0 on rows 1 and 2 (instead of recomputing eh_proj with mask embedding)
    {
        auto g0 = g;
        g0.layers = 0U;  // isolate mtp_fusion -> final_norm with no cross-row attention mixing
        const auto f_anchor3 = dfly::draft(g0, dfly::parse_variant("hc=off,fus=e+g"), *w, t, 3U, pos, h, 4U);
        const auto e0 = t.embed(3U);
        const auto em = t.embed(g0.mask_id);
        auto eh_in = rms_bf16(e0, w->tensor("mtp_fusion.enorm.weight"), g0.eps);
        const auto hn = rms_bf16(h, w->tensor("mtp_fusion.hnorm.weight"), g0.eps);
        eh_in.insert(eh_in.end(), hn.begin(), hn.end());
        const auto eh0 = linear_bf16(w->tensor("mtp_fusion.eh_proj.weight"), eh_in, g0.hidden);
        const auto& fn = w->tensor("final_norm.weight");
        const auto expected_row = [&](std::span<const float> base_e, const char* gate_name) {
            std::vector<float> x(base_e.begin(), base_e.end());
            if (gate_name != nullptr) {
                const auto& gt = w->tensor(gate_name);
                for (std::size_t i = 0; i < g0.hidden; ++i) x[i] = bf16_r(x[i] + bf16_r(gt[i] * eh0[i]));
            }
            return rms_bf16(x, fn, g0.eps);
        };
        const auto exp0 = expected_row(e0, "mtp_fusion.gate");
        const auto exp1 = expected_row(em, "mtp_fusion.gate1");
        const auto exp2 = expected_row(em, "mtp_fusion.gate2");
        const auto exp3 = expected_row(em, nullptr);
        auto slice = [&](const std::vector<float>& rows, std::size_t r) {
            return std::vector<float>(rows.begin() + static_cast<std::ptrdiff_t>(r * g0.hidden),
                                      rows.begin() + static_cast<std::ptrdiff_t>((r + 1U) * g0.hidden));
        };
        check(same(slice(f_anchor3.final_rows, 0), exp0, g0.hidden), "fuse012 row 0 matches e0 + gate * eh0");
        check(same(slice(f_anchor3.final_rows, 1), exp1, g0.hidden), "fuse012 row 1 reuses anchor eh0 with gate1");
        check(same(slice(f_anchor3.final_rows, 2), exp2, g0.hidden), "fuse012 row 2 reuses anchor eh0 with gate2");
        check(same(slice(f_anchor3.final_rows, 3), exp3, g0.hidden), "fuse012 row 3 stays pure mask embedding");

        // Changing anchor token changes rows 1 and 2 even at layers=0 (impossible if eh_proj used mask embedding)
        const auto f_anchor4 = dfly::draft(g0, dfly::parse_variant("hc=off,fus=e+g"), *w, t, 4U, pos, h, 4U);
        check(!same(slice(f_anchor3.final_rows, 1), slice(f_anchor4.final_rows, 1), g0.hidden),
              "fuse012 row 1 depends on anchor embedding via eh0");
        check(!same(slice(f_anchor3.final_rows, 2), slice(f_anchor4.final_rows, 2), g0.hidden),
              "fuse012 row 2 depends on anchor embedding via eh0");
        check(same(slice(f_anchor3.final_rows, 3), slice(f_anchor4.final_rows, 3), g0.hidden),
              "fuse012 row 3 does not depend on anchor at layers=0");
    }

    // fuse012 actually affects rows 1 and 2 compared to slot0 (fuse012=false)
    auto g_slot0 = g;
    g_slot0.fuse012 = false;
    const auto slot0_run = dfly::draft(g_slot0, dfly::parse_variant("hc=off"), *w, t, 3U, pos, h, g.block);
    check(same(slot0_run.final_rows, off.final_rows, g.hidden), "fuse012 leaves row 0 identical to slot0");
    bool row1_diff = false;
    for (std::size_t i = 0; i < g.hidden; ++i)
        row1_diff = row1_diff || slot0_run.final_rows[g.hidden + i] != off.final_rows[g.hidden + i];
    check(row1_diff, "fuse012 gate1 changes row 1 relative to slot0");

    // Missing hidden_correction refuses hidden_residual cleanly
    bool threw = false;
    try { (void)dfly::draft(g, dfly::parse_variant("hc=mask+"), *w, t, 3U, pos, h, g.block); }
    catch (const std::invalid_argument&) { threw = true; }
    check(threw, "missing hidden_correction refuses hc=mask+");
}

void real_shard_header_test(const std::filesystem::path& shard, const std::filesystem::path* config, bool verify_pack) {
    const auto g = dfly::Geometry::from_shard(shard);
    check(g.is_v41() && g.layers == 5U && g.hidden == 3072U && g.heads == 32U && g.q_lora == 1024U &&
              g.kv_lora == 512U && g.nope == 192U && g.rope == 64U && g.v_head == 256U && g.ff == 9216U &&
              g.block == 7U && g.sample_from_anchor && g.attn_causal && g.attn_post_proj_norm && g.fuse012 &&
              !g.has_hidden_correction && g.has_logit_correction && g.lc_rank == 128U && g.lc_ff == 3072U &&
              g.lc_slots == 7U && g.vocab == 120832U && g.confidence_with_lc && g.confidence_width() == 3200U,
          "real v4.1 shard Geometry::from_shard matches official spec");
    if (config) {
        const auto gc = dfly::Geometry::from_config_json(*config);
        check(gc.block == g.block && gc.sample_from_anchor == g.sample_from_anchor && gc.layers == g.layers &&
                  gc.hidden == g.hidden && gc.ff == g.ff && gc.fuse012 == g.fuse012 &&
                  gc.has_hidden_correction == g.has_hidden_correction &&
                  gc.has_logit_correction == g.has_logit_correction && gc.lc_rank == g.lc_rank &&
                  gc.lc_ff == g.lc_ff && gc.lc_slots == g.lc_slots && gc.confidence_with_lc == g.confidence_with_lc &&
                  gc.has_own_lm_head == g.has_own_lm_head && gc.attn_causal && gc.attn_post_proj_norm,
              "real config.json agrees with real shard header");
    }
    if (verify_pack) {
        auto sw = dfly::shard_weights(shard);
        const auto p = dfly::build_pack(g, *sw, 43U, dfly::PackFormat::q8_0, true);
        const std::size_t expected_tensors = std::size_t{g.layers} * 16U + 16U + (g.has_own_lm_head ? 1U : 0U);
        check(p.tensors.size() == expected_tensors && p.has_own_lm_head == g.has_own_lm_head,
              "real shard build_pack(q8_0) packed every expected tensor");
        check(p.at("dfly.lc_out").ggml_type == dfly::kGgmlQ8_0 &&
                  p.at("dfly.lc_out").dims == std::vector<std::uint64_t>{128U, 120832U},
              "real shard dfly.lc_out Q8_0 shape");
        if (g.has_own_lm_head) {
            check(p.has("dfly.lm_head") && p.at("dfly.lm_head").ggml_type == dfly::kGgmlQ8_0 &&
                      p.at("dfly.lm_head").dims == std::vector<std::uint64_t>{3072U, 120832U},
                  "real shard dfly.lm_head Q8_0 shape");
        }
        std::printf("real DFly2 v4.1 shard packed (q8_0, read-only): tensors=%zu total_bytes=%llu own_head=%d\n",
                    p.tensors.size(), static_cast<unsigned long long>(p.total_bytes()), int(p.has_own_lm_head));
    }
    std::printf("real DFly2 v4.1 shard verified (%s): block=%u sample_from_anchor=%d layers=%u hidden=%u fuse012=%d own_head=%d lc(rank=%u ff=%u slots=%u vocab=%u) conf_w=%u\n",
                verify_pack ? "header+pack" : "header-only", g.block, int(g.sample_from_anchor), g.layers, g.hidden,
                int(g.fuse012), int(g.has_own_lm_head), g.lc_rank, g.lc_ff, g.lc_slots, g.vocab, g.confidence_width());
}

}  // namespace

int main(int argc, char** argv) {
    try {
        policy_and_geometry_tests();
        pack_v41_tests();
        config_json_and_index_tests();
        quantized_shard_tests();
        ref_v41_tests();
        if (argc > 1) {
            std::filesystem::path shard;
            std::filesystem::path cfg;
            bool has_cfg = false;
            bool verify_pack = false;
            for (int i = 1; i < argc; ++i) {
                const std::string arg = argv[i];
                if (arg == "--pack") verify_pack = true;
                else if (shard.empty()) shard = arg;
                else if (!has_cfg) { cfg = arg; has_cfg = true; }
            }
            if (!shard.empty()) real_shard_header_test(shard, has_cfg ? &cfg : nullptr, verify_pack);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL exception: %s\n", e.what());
        return 1;
    }
    if (failures) return 1;
    std::printf("hy4 dfly v4.1 tests: PASS\n");
    return 0;
}
