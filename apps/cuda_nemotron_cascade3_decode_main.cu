// strix-cuda-nemotron-cascade3:
// End-to-end NVIDIA Nemotron-Labs-Cascade-3-30B-A3B CUDA sm_120a CLI, parity verifier, and benchmark.
//
// Usage:
//   strix-cuda-nemotron-cascade3 --parity-test [--device 0]
//   strix-cuda-nemotron-cascade3 --model-dir <DIR> [--prompt-ids 1,2,3 | --text "Hello"]
//                                [--max-new-tokens 64] [--max-positions 16384] [--no-graph] [--bench]

#include "strix/nemotron_cascade3/cuda_engine.hpp"
#include "strix/nemotron_cascade3/reference_cpu.hpp"
#include "strix/serve/json.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace c3 = strix::nemotron_cascade3;
namespace ref = strix::nemotron_cascade3::ref;

namespace {

// Minimal Hugging Face ByteLevel BPE tokenizer reader (loads tokenizer.json for --text and live detokenization).
class SimpleHfByteBpe {
public:
    bool load(const std::filesystem::path& tokenizer_json) {
        std::ifstream in(tokenizer_json, std::ios::binary);
        if (!in) return false;
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto root = strix::serve::parse_json(text);
        const auto* model = root.find("model");
        if (!model || !model->is_object()) return false;
        const auto* vocab = model->find("vocab");
        if (!vocab || !vocab->is_object()) return false;

        init_byte_tables();

        std::size_t max_id = 0U;
        for (const auto& [tok, id_val] : vocab->as_object()) {
            const auto id = static_cast<std::size_t>(id_val.as_int());
            if (id > max_id) max_id = id;
        }
        if (const auto* added = root.find("added_tokens"); added && added->is_array()) {
            for (const auto& item : added->as_array()) {
                const auto* id_v = item.find("id");
                if (id_v && id_v->is_number()) {
                    const auto id = static_cast<std::size_t>(id_v->as_int());
                    if (id > max_id) max_id = id;
                }
            }
        }

        id_to_raw_.assign(max_id + 1U, {});
        id_is_special_.assign(max_id + 1U, false);
        token_to_id_.reserve(max_id + 1U);

        for (const auto& [tok, id_val] : vocab->as_object()) {
            const auto id = static_cast<std::uint32_t>(id_val.as_int());
            id_to_raw_[id] = tok;
            token_to_id_[tok] = id;
        }
        if (const auto* added = root.find("added_tokens"); added && added->is_array()) {
            for (const auto& item : added->as_array()) {
                const auto* id_v = item.find("id");
                const auto* content_v = item.find("content");
                if (id_v && content_v && id_v->is_number() && content_v->is_string()) {
                    const auto id = static_cast<std::uint32_t>(id_v->as_int());
                    id_to_raw_[id] = content_v->as_string();
                    id_is_special_[id] = true;
                    special_to_id_[content_v->as_string()] = id;
                }
            }
        }

        if (const auto* merges = model->find("merges"); merges && merges->is_array()) {
            merge_ranks_.reserve(merges->size());
            std::uint32_t rank = 0U;
            for (const auto& m : merges->as_array()) {
                if (m.is_string()) {
                    merge_ranks_[m.as_string()] = rank++;
                } else if (m.is_array() && m.size() == 2U) {
                    merge_ranks_[m.as_array()[0].as_string() + " " + m.as_array()[1].as_string()] = rank++;
                }
            }
        }
        loaded_ = true;
        return true;
    }

    [[nodiscard]] bool loaded() const noexcept { return loaded_; }

    [[nodiscard]] std::string decode_token(std::uint32_t id) const {
        if (!loaded_ || id >= id_to_raw_.size()) return "<" + std::to_string(id) + ">";
        if (id_is_special_[id]) return id_to_raw_[id];
        return decode_byte_level(id_to_raw_[id]);
    }

    [[nodiscard]] std::string decode(const std::vector<std::uint32_t>& ids) const {
        std::string out;
        for (const std::uint32_t id : ids) out += decode_token(id);
        return out;
    }

    // Simple BPE encoder (splits on exact special tokens, byte-level encodes words with whitespace prefix, runs BPE merges).
    [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text) const {
        std::vector<std::uint32_t> ids;
        if (!loaded_ || text.empty()) return ids;

        // Split on special tokens if present, otherwise whitespace/word chunks.
        std::size_t pos = 0U;
        while (pos < text.size()) {
            // Check longest special token match at pos
            std::size_t best_len = 0U;
            std::uint32_t best_id = 0U;
            for (const auto& [sp, id] : special_to_id_) {
                if (!sp.empty() && sp.size() > best_len && pos + sp.size() <= text.size() &&
                    text.compare(pos, sp.size(), sp) == 0) {
                    best_len = sp.size();
                    best_id = id;
                }
            }
            if (best_len > 0U) {
                ids.push_back(best_id);
                pos += best_len;
                continue;
            }

            // Collect one plain piece (optional leading space + contiguous non-space, or single newline/punct run).
            std::size_t end = pos;
            if (text[end] == '\n' || text[end] == '\r') {
                while (end < text.size() && (text[end] == '\n' || text[end] == '\r')) ++end;
            } else {
                if (text[end] == ' ') ++end;
                while (end < text.size() && text[end] != ' ' && text[end] != '\n' && text[end] != '\r') {
                    // Stop if a special token starts here
                    bool sp_start = false;
                    for (const auto& [sp, id] : special_to_id_) {
                        (void)id;
                        if (!sp.empty() && pos < end && end + sp.size() <= text.size() &&
                            text.compare(end, sp.size(), sp) == 0) {
                            sp_start = true;
                            break;
                        }
                    }
                    if (sp_start) break;
                    ++end;
                }
            }
            if (end == pos) end = pos + 1U;
            encode_bpe_piece(text.substr(pos, end - pos), ids);
            pos = end;
        }
        return ids;
    }

private:
    bool loaded_ = false;
    std::array<std::string, 256> byte_to_utf8_{};
    std::unordered_map<std::uint32_t, std::uint8_t> cp_to_byte_;
    std::vector<std::string> id_to_raw_;
    std::vector<bool> id_is_special_;
    std::unordered_map<std::string, std::uint32_t> token_to_id_;
    std::unordered_map<std::string, std::uint32_t> special_to_id_;
    std::unordered_map<std::string, std::uint32_t> merge_ranks_;

    static std::string utf8_encode(std::uint32_t cp) {
        std::string s;
        if (cp < 0x80U) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800U) {
            s.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
            s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else {
            s.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
            s.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
            s.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
        return s;
    }

    void init_byte_tables() {
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b) direct[static_cast<std::size_t>(b)] = true;
        for (int b = 161; b <= 172; ++b) direct[static_cast<std::size_t>(b)] = true;
        for (int b = 174; b <= 255; ++b) direct[static_cast<std::size_t>(b)] = true;

        std::uint32_t next_cp = 256U;
        for (std::uint32_t b = 0U; b < 256U; ++b) {
            const std::uint32_t cp = direct[b] ? b : next_cp++;
            byte_to_utf8_[b] = utf8_encode(cp);
            cp_to_byte_[cp] = static_cast<std::uint8_t>(b);
        }
    }

    [[nodiscard]] std::string decode_byte_level(const std::string& raw) const {
        std::string out;
        out.reserve(raw.size());
        std::size_t i = 0U;
        while (i < raw.size()) {
            const auto c0 = static_cast<std::uint8_t>(raw[i]);
            std::uint32_t cp = 0U;
            if ((c0 & 0x80U) == 0U) {
                cp = c0;
                i += 1U;
            } else if ((c0 & 0xE0U) == 0xC0U && i + 1U < raw.size()) {
                cp = ((c0 & 0x1FU) << 6U) | (static_cast<std::uint8_t>(raw[i + 1U]) & 0x3FU);
                i += 2U;
            } else if ((c0 & 0xF0U) == 0xE0U && i + 2U < raw.size()) {
                cp = ((c0 & 0x0FU) << 12U) |
                     ((static_cast<std::uint8_t>(raw[i + 1U]) & 0x3FU) << 6U) |
                     (static_cast<std::uint8_t>(raw[i + 2U]) & 0x3FU);
                i += 3U;
            } else {
                out.push_back(static_cast<char>(c0));
                i += 1U;
                continue;
            }
            if (const auto it = cp_to_byte_.find(cp); it != cp_to_byte_.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                out += utf8_encode(cp);
            }
        }
        return out;
    }

    void encode_bpe_piece(std::string_view piece, std::vector<std::uint32_t>& out) const {
        std::vector<std::string> syms;
        syms.reserve(piece.size());
        for (const char ch : piece) {
            syms.push_back(byte_to_utf8_[static_cast<std::uint8_t>(ch)]);
        }
        while (syms.size() >= 2U) {
            std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
            std::size_t best_idx = syms.size();
            for (std::size_t i = 0U; i + 1U < syms.size(); ++i) {
                const auto it = merge_ranks_.find(syms[i] + " " + syms[i + 1U]);
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == syms.size()) break;
            syms[best_idx] += syms[best_idx + 1U];
            syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1U));
        }
        for (const auto& s : syms) {
            if (const auto it = token_to_id_.find(s); it != token_to_id_.end()) {
                out.push_back(it->second);
            }
        }
    }
};

std::vector<std::uint32_t> parse_csv_u32(std::string_view s) {
    std::vector<std::uint32_t> out;
    std::string tmp(s);
    for (char& ch : tmp) {
        if (ch == ',') ch = ' ';
    }
    std::istringstream iss(tmp);
    std::uint64_t v = 0ULL;
    while (iss >> v) out.push_back(static_cast<std::uint32_t>(v));
    return out;
}

bool check_finite_logits(const std::vector<float>& logits, float& min_v, float& max_v) {
    min_v = std::numeric_limits<float>::infinity();
    max_v = -std::numeric_limits<float>::infinity();
    for (const float v : logits) {
        if (!std::isfinite(v)) return false;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    return true;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0U; i < a.size(); ++i) {
        const double x = a[i];
        const double y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return denom > 0.0 ? (dot / denom) : 0.0;
}

std::uint32_t argmax_vec(const std::vector<float>& v) {
    std::uint32_t best = 0U;
    for (std::uint32_t i = 1U; i < v.size(); ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

c3::WeightQuant parse_quant_arg(std::string_view s) {
    if (s == "bf16" || s == "exact") return c3::WeightQuant::bf16;
    if (s == "fp8" || s == "fast") return c3::WeightQuant::fp8;
    if (s == "nvfp4" || s == "w4" || s == "fp4" || s == "turbo") return c3::WeightQuant::nvfp4;
    throw std::invalid_argument("unknown --quant/--profile value: " + std::string(s));
}

c3::LmHeadQuant parse_lm_head_quant_arg(std::string_view s) {
    if (s == "auto") return c3::LmHeadQuant::auto_match;
    if (s == "bf16") return c3::LmHeadQuant::bf16;
    if (s == "fp8") return c3::LmHeadQuant::fp8;
    if (s == "nvfp4" || s == "w4" || s == "fp4") return c3::LmHeadQuant::nvfp4;
    throw std::invalid_argument("unknown --lm-head-quant value: " + std::string(s));
}

// Micro-shape parity test against FP32 CPU oracle (strix::nemotron_cascade3::ref::forward_tokens).
// Tests a 3-layer hybrid 'M*E' model (Mamba-2 + NoPE GQA Attention + Unary ReLU^2 MoE)
// covering prefill + multi-step decode (both eager and CUDA Graph) vs exact FP32 host reference.
int run_micro_parity_test(int device_index) {
    std::printf("=== Nemotron-Cascade-3 CUDA vs FP32 Host Oracle Micro-Parity Test ===\n");
    c3::Config cfg{};
    cfg.layers = 3U;
    cfg.hybrid_override_pattern = "M*E";
    cfg.hidden = 64U;
    cfg.vocab = 128U;
    cfg.context = 256U;
    cfg.rms_eps = 1e-5f;
    cfg.tie_word_embeddings = false;
    cfg.mamba_num_heads = 4U;
    cfg.mamba_head_dim = 16U;
    cfg.ssm_state_size = 16U;
    cfg.n_groups = 2U;
    cfg.conv_kernel = 4U;
    cfg.conv_bias = true;
    cfg.chunk_size = 8U;
    cfg.n_routed_experts = 8U;
    cfg.num_experts_per_tok = 2U;
    cfg.n_shared_experts = 1U;
    cfg.moe_intermediate_size = 32U;
    cfg.shared_intermediate_size = 64U;
    cfg.n_group = 1U;
    cfg.topk_group = 1U;
    cfg.norm_topk_prob = true;
    cfg.routed_scaling_factor = 2.5f;
    cfg.num_attention_heads = 4U;
    cfg.num_key_value_heads = 2U;
    cfg.head_dim = 32U;
    cfg.rotary_dim = 0U;
    c3::validate_config(cfg);

    std::mt19937 rng(42U);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    auto fill_vec = [&](std::size_t n, float scale = 1.0f) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng) * scale;
        return v;
    };

    ref::BackboneWeights w{};
    w.embeddings = fill_vec(static_cast<std::size_t>(cfg.vocab) * cfg.hidden);
    w.norm_f = fill_vec(cfg.hidden);
    for (float& x : w.norm_f) x = 1.0f + 0.1f * x;
    w.lm_head = fill_vec(static_cast<std::size_t>(cfg.vocab) * cfg.hidden);
    w.layers.resize(3U);

    // Layer 0: Mamba-2
    w.layers[0].kind = c3::LayerKind::mamba2;
    w.layers[0].norm_weight = fill_vec(cfg.hidden);
    for (float& x : w.layers[0].norm_weight) x = 1.0f + 0.1f * x;
    w.layers[0].mamba2.in_proj = fill_vec(static_cast<std::size_t>(cfg.mamba_in_proj_width()) * cfg.hidden, 0.5f);
    w.layers[0].mamba2.out_proj = fill_vec(static_cast<std::size_t>(cfg.hidden) * cfg.mamba_d_inner(), 0.5f);
    w.layers[0].mamba2.conv_weight = fill_vec(static_cast<std::size_t>(cfg.mamba_conv_channels()) * cfg.conv_kernel, 0.5f);
    w.layers[0].mamba2.conv_bias = fill_vec(cfg.mamba_conv_channels(), 0.1f);
    w.layers[0].mamba2.dt_bias = fill_vec(cfg.mamba_num_heads, 0.2f);
    w.layers[0].mamba2.a_log = fill_vec(cfg.mamba_num_heads, 0.3f);
    w.layers[0].mamba2.d = fill_vec(cfg.mamba_num_heads, 0.5f);
    w.layers[0].mamba2.norm_weight = fill_vec(cfg.mamba_d_inner());
    for (float& x : w.layers[0].mamba2.norm_weight) x = 1.0f + 0.1f * x;

    // Layer 1: NoPE GQA Attention
    w.layers[1].kind = c3::LayerKind::attention;
    w.layers[1].norm_weight = fill_vec(cfg.hidden);
    for (float& x : w.layers[1].norm_weight) x = 1.0f + 0.1f * x;
    w.layers[1].attention.q_proj = fill_vec(static_cast<std::size_t>(cfg.attn_q_width()) * cfg.hidden, 0.5f);
    w.layers[1].attention.k_proj = fill_vec(static_cast<std::size_t>(cfg.attn_kv_width()) * cfg.hidden, 0.5f);
    w.layers[1].attention.v_proj = fill_vec(static_cast<std::size_t>(cfg.attn_kv_width()) * cfg.hidden, 0.5f);
    w.layers[1].attention.o_proj = fill_vec(static_cast<std::size_t>(cfg.hidden) * cfg.attn_q_width(), 0.5f);

    // Layer 2: Unary ReLU^2 MoE
    w.layers[2].kind = c3::LayerKind::moe;
    w.layers[2].norm_weight = fill_vec(cfg.hidden);
    for (float& x : w.layers[2].norm_weight) x = 1.0f + 0.1f * x;
    w.layers[2].moe.router_weight = fill_vec(static_cast<std::size_t>(cfg.n_routed_experts) * cfg.hidden, 0.5f);
    w.layers[2].moe.e_score_correction_bias = fill_vec(cfg.n_routed_experts, 0.1f);
    w.layers[2].moe.shared_expert.intermediate = cfg.shared_intermediate_size;
    w.layers[2].moe.shared_expert.up_proj =
        fill_vec(static_cast<std::size_t>(cfg.shared_intermediate_size) * cfg.hidden, 0.5f);
    w.layers[2].moe.shared_expert.down_proj =
        fill_vec(static_cast<std::size_t>(cfg.hidden) * cfg.shared_intermediate_size, 0.5f);
    w.layers[2].moe.experts.resize(cfg.n_routed_experts);
    for (std::uint32_t e = 0U; e < cfg.n_routed_experts; ++e) {
        w.layers[2].moe.experts[e].intermediate = cfg.moe_intermediate_size;
        w.layers[2].moe.experts[e].up_proj =
            fill_vec(static_cast<std::size_t>(cfg.moe_intermediate_size) * cfg.hidden, 0.5f);
        w.layers[2].moe.experts[e].down_proj =
            fill_vec(static_cast<std::size_t>(cfg.hidden) * cfg.moe_intermediate_size, 0.5f);
    }

    // Prompt (13 tokens -> tests non-multiple-of-chunk_size=8 tail) + 4 decode steps.
    const std::vector<std::uint32_t> prompt = {1, 7, 13, 25, 42, 3, 99, 64, 18, 55, 11, 88, 5};
    const std::vector<std::uint32_t> decode_toks = {12, 34, 56, 78};

    // CPU FP32 oracle
    auto cpu_state = ref::init_backbone_state(cfg);
    const auto cpu_pf_logits =
        ref::forward_tokens(cfg, w, prompt, c3::MambaPrefillMode::chunked_ssd, c3::LogitRows::last, cpu_state);

    // GPU engine (BF16 weights, CUDA Graph enabled)
    c3::CudaEngineOptions opts{};
    opts.device_index = device_index;
    opts.max_positions = 128U;
    opts.max_prefill_chunk = 32U;
    opts.use_cuda_graph = true;
    opts.quiet = true;
    auto eng = c3::CudaEngine::from_host_weights(cfg, w, opts);

    const std::uint32_t gpu_pf_tok = eng->prefill(prompt, true);
    std::vector<float> gpu_pf_logits(cfg.vocab);
    eng->copy_last_logits(gpu_pf_logits);

    auto max_abs_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        float m = 0.0f;
        for (std::size_t i = 0U; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
        return m;
    };
    auto argmax_cpu = [](const std::vector<float>& v) {
        std::uint32_t best = 0U;
        for (std::uint32_t i = 1U; i < v.size(); ++i) {
            if (v[i] > v[best]) best = i;
        }
        return best;
    };

    const float pf_diff = max_abs_diff(cpu_pf_logits, gpu_pf_logits);
    const std::uint32_t cpu_pf_tok = argmax_cpu(cpu_pf_logits);
    std::printf("  prefill(13): cpu_tok=%u gpu_tok=%u max_abs_diff=%.6f\n", cpu_pf_tok, gpu_pf_tok, pf_diff);
    if (!std::isfinite(pf_diff) || pf_diff > 0.05f || cpu_pf_tok != gpu_pf_tok) {
        std::fprintf(stderr, "FAIL: prefill parity mismatch!\n");
        return 1;
    }

    // Multi-step decode with CUDA Graph
    for (std::size_t s = 0U; s < decode_toks.size(); ++s) {
        const std::array<std::uint32_t, 1> t_arr{decode_toks[s]};
        const auto cpu_dec_logits =
            ref::forward_tokens(cfg, w, t_arr, c3::MambaPrefillMode::step, c3::LogitRows::last, cpu_state);
        const std::uint32_t gpu_dec_tok = eng->decode_step(decode_toks[s], true);
        std::vector<float> gpu_dec_logits(cfg.vocab);
        eng->copy_last_logits(gpu_dec_logits);

        const float diff = max_abs_diff(cpu_dec_logits, gpu_dec_logits);
        const std::uint32_t cpu_dec_tok = argmax_cpu(cpu_dec_logits);
        std::printf("  decode[%zu] (graph): cpu_tok=%u gpu_tok=%u max_abs_diff=%.6f\n",
                    s, cpu_dec_tok, gpu_dec_tok, diff);
        if (!std::isfinite(diff) || diff > 0.05f || cpu_dec_tok != gpu_dec_tok) {
            std::fprintf(stderr, "FAIL: decode[%zu] parity mismatch!\n", s);
            return 1;
        }
    }

    // Verify graph vs eager bitwise agreement
    eng->reset();
    eng->set_use_cuda_graph(false);
    (void)eng->prefill(prompt, true);
    std::vector<float> eager_logits(cfg.vocab);
    for (std::uint32_t tok : decode_toks) (void)eng->decode_step(tok, true);
    eng->copy_last_logits(eager_logits);

    eng->reset();
    eng->set_use_cuda_graph(true);
    (void)eng->prefill(prompt, true);
    std::vector<float> graph_logits(cfg.vocab);
    for (std::uint32_t tok : decode_toks) (void)eng->decode_step(tok, true);
    eng->copy_last_logits(graph_logits);

    const float ge_diff = max_abs_diff(eager_logits, graph_logits);
    std::printf("  graph vs eager max_abs_diff=%.9f\n", ge_diff);
    if (ge_diff != 0.0f) {
        std::fprintf(stderr, "FAIL: CUDA Graph vs eager not bitwise identical!\n");
        return 1;
    }

    // Also test full head_dim=128 FlashAttention (gqa_fa_wide_kernel, rows >= 16) vs CPU oracle!
    {
        c3::Config fa_cfg = cfg;
        fa_cfg.layers = 1U;
        fa_cfg.hybrid_override_pattern = "*";
        fa_cfg.hidden = 128U;
        fa_cfg.num_attention_heads = 16U;
        fa_cfg.num_key_value_heads = 2U;
        fa_cfg.head_dim = 128U;
        c3::validate_config(fa_cfg);

        ref::BackboneWeights fw{};
        fw.embeddings = fill_vec(static_cast<std::size_t>(fa_cfg.vocab) * fa_cfg.hidden, 0.3f);
        fw.norm_f = fill_vec(fa_cfg.hidden);
        for (float& x : fw.norm_f) x = 1.0f + 0.1f * x;
        fw.lm_head = fill_vec(static_cast<std::size_t>(fa_cfg.vocab) * fa_cfg.hidden, 0.3f);
        fw.layers.resize(1U);
        fw.layers[0].kind = c3::LayerKind::attention;
        fw.layers[0].norm_weight = fill_vec(fa_cfg.hidden);
        for (float& x : fw.layers[0].norm_weight) x = 1.0f + 0.1f * x;
        fw.layers[0].attention.q_proj = fill_vec(static_cast<std::size_t>(fa_cfg.attn_q_width()) * fa_cfg.hidden, 0.2f);
        fw.layers[0].attention.k_proj = fill_vec(static_cast<std::size_t>(fa_cfg.attn_kv_width()) * fa_cfg.hidden, 0.2f);
        fw.layers[0].attention.v_proj = fill_vec(static_cast<std::size_t>(fa_cfg.attn_kv_width()) * fa_cfg.hidden, 0.2f);
        fw.layers[0].attention.o_proj = fill_vec(static_cast<std::size_t>(fa_cfg.hidden) * fa_cfg.attn_q_width(), 0.2f);

        std::vector<std::uint32_t> fa_prompt(32U);
        for (std::uint32_t i = 0U; i < 32U; ++i) fa_prompt[i] = (i * 7U + 3U) % fa_cfg.vocab;

        auto fa_cpu_st = ref::init_backbone_state(fa_cfg);
        const auto fa_cpu_logits =
            ref::forward_tokens(fa_cfg, fw, fa_prompt, c3::MambaPrefillMode::chunked_ssd, c3::LogitRows::last, fa_cpu_st);

        auto fa_eng = c3::CudaEngine::from_host_weights(fa_cfg, fw, opts);
        const std::uint32_t fa_gpu_tok = fa_eng->prefill(fa_prompt, true);
        std::vector<float> fa_gpu_logits(fa_cfg.vocab);
        fa_eng->copy_last_logits(fa_gpu_logits);
        const float fa_diff = max_abs_diff(fa_cpu_logits, fa_gpu_logits);
        const std::uint32_t fa_cpu_tok = argmax_cpu(fa_cpu_logits);
        std::printf("  gqa_fa_wide(32x16Q/2KV/D128): cpu_tok=%u gpu_tok=%u max_abs_diff=%.6f\n",
                    fa_cpu_tok, fa_gpu_tok, fa_diff);
        if (!std::isfinite(fa_diff) || fa_diff > 0.05f || fa_cpu_tok != fa_gpu_tok) {
            std::fprintf(stderr, "FAIL: gqa_fa_wide parity mismatch!\n");
            return 1;
        }
    }

    // Also test FP8 and NVFP4 micro-parity (finite, high cosine vs CPU FP32 oracle, bitwise graph vs eager)
    for (const c3::WeightQuant q : {c3::WeightQuant::fp8, c3::WeightQuant::nvfp4}) {
        c3::CudaEngineOptions qopts = opts;
        qopts.quant = q;
        qopts.lm_head_quant = (q == c3::WeightQuant::fp8) ? c3::LmHeadQuant::fp8 : c3::LmHeadQuant::nvfp4;
        auto qeng = c3::CudaEngine::from_host_weights(cfg, w, qopts);

        (void)qeng->prefill(prompt, true);
        std::vector<float> q_pf_logits(cfg.vocab);
        qeng->copy_last_logits(q_pf_logits);
        float qmn = 0.0f, qmx = 0.0f;
        if (!check_finite_logits(q_pf_logits, qmn, qmx)) {
            std::fprintf(stderr, "FAIL: %s prefill produced non-finite logits!\n", c3::weight_quant_name(q));
            return 1;
        }
        const double pf_cos = cosine_similarity(cpu_pf_logits, q_pf_logits);

        // Decode with CUDA Graph
        std::vector<float> q_graph_logits(cfg.vocab);
        for (std::uint32_t tok : decode_toks) (void)qeng->decode_step(tok, true);
        qeng->copy_last_logits(q_graph_logits);
        if (!check_finite_logits(q_graph_logits, qmn, qmx)) {
            std::fprintf(stderr, "FAIL: %s decode produced non-finite logits!\n", c3::weight_quant_name(q));
            return 1;
        }

        // Compare CUDA Graph vs Eager (must be bitwise exact 0.000000000!)
        qeng->reset();
        qeng->set_use_cuda_graph(false);
        (void)qeng->prefill(prompt, true);
        std::vector<float> q_eager_logits(cfg.vocab);
        for (std::uint32_t tok : decode_toks) (void)qeng->decode_step(tok, true);
        qeng->copy_last_logits(q_eager_logits);
        const float q_ge = max_abs_diff(q_eager_logits, q_graph_logits);

        // Compare against BF16 decode logits
        const double dec_cos = cosine_similarity(graph_logits, q_graph_logits);
        std::printf("  quant=%-5s: prefill_cos=%.5f decode_cos=%.5f graph_vs_eager=%.9f\n",
                    c3::weight_quant_name(q), pf_cos, dec_cos, q_ge);
        const double min_cos = (q == c3::WeightQuant::fp8) ? 0.99 : 0.78;
        if (pf_cos < min_cos || dec_cos < min_cos || q_ge != 0.0f) {
            std::fprintf(stderr, "FAIL: %s micro-parity check failed (pf_cos=%.5f dec_cos=%.5f ge=%.9f)!\n",
                         c3::weight_quant_name(q), pf_cos, dec_cos, q_ge);
            return 1;
        }
    }

    std::printf("PASS: All micro-parity checks passed!\n");
    return 0;
}

void run_benchmarks(c3::CudaEngine& eng) {
    std::printf("\n=== Nemotron-Labs-Cascade-3-30B-A3B [%s / lm=%s] Benchmarks (GPU %d: %s, sm_%d%d) ===\n",
                c3::weight_quant_name(eng.stats().quant),
                c3::weight_quant_name(eng.stats().lm_head_quant),
                0, eng.stats().device_name.c_str(), eng.stats().sm_major, eng.stats().sm_minor);

    const std::vector<std::uint32_t> prefill_lengths = {512U, 2048U, 8192U};
    std::vector<float> logits(eng.config().vocab);

    for (const std::uint32_t len : prefill_lengths) {
        if (len + 64U > eng.config().context) continue;
        std::vector<std::uint32_t> toks(len);
        for (std::uint32_t i = 0U; i < len; ++i) toks[i] = 100U + (i * 131U) % 50000U;

        // Warmup run (also warms cuBLAS workspace / heuristics)
        eng.reset();
        (void)eng.prefill(toks, true);

        // Measured run
        eng.reset();
        const auto t0 = std::chrono::steady_clock::now();
        const std::uint32_t next_tok = eng.prefill(toks, true);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        eng.copy_last_logits(logits);
        float mn = 0.0f, mx = 0.0f;
        const bool ok = check_finite_logits(logits, mn, mx);
        std::printf("  prefill %4u tok: %7.2f ms | %9.1f tok/s | next_tok=%u | logits=[%.2f, %.2f] finite=%s\n",
                    len, sec * 1e3, static_cast<double>(len) / sec, next_tok, mn, mx, ok ? "YES" : "NO");
        if (!ok) throw std::runtime_error("Non-finite logits detected during prefill benchmark!");
    }

    // C=1 Decode benchmark (64 tokens after 128-token prompt): eager vs CUDA Graph
    const std::uint32_t prompt_len = 128U;
    const std::uint32_t decode_steps = 64U;
    std::vector<std::uint32_t> prompt(prompt_len);
    for (std::uint32_t i = 0U; i < prompt_len; ++i) prompt[i] = 200U + (i * 37U) % 20000U;

    for (const bool use_graph : {false, true}) {
        eng.set_use_cuda_graph(use_graph);
        eng.reset();
        std::uint32_t tok = eng.prefill(prompt, true);

        // Warmup 4 decode steps (captures CUDA graph on step 0 when use_graph == true)
        for (int w = 0; w < 4; ++w) tok = eng.decode_step(tok, true);

        const auto t0 = std::chrono::steady_clock::now();
        for (std::uint32_t s = 0U; s < decode_steps; ++s) {
            tok = eng.decode_step(tok, true);
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double ms_per_step = (sec * 1e3) / static_cast<double>(decode_steps);
        const double tok_per_s = static_cast<double>(decode_steps) / sec;

        eng.copy_last_logits(logits);
        float mn = 0.0f, mx = 0.0f;
        const bool ok = check_finite_logits(logits, mn, mx);
        std::printf("  decode C=1 (%s, %u steps @ ctx=%u..%u): %.3f ms/step | %7.2f tok/s | last_tok=%u | finite=%s\n",
                    use_graph ? "CUDA Graph" : "Eager     ",
                    decode_steps, prompt_len + 4U, prompt_len + 4U + decode_steps,
                    ms_per_step, tok_per_s, tok, ok ? "YES" : "NO");
        if (!ok) throw std::runtime_error("Non-finite logits detected during decode benchmark!");
    }
}

void print_profile_breakdown(c3::CudaEngine& eng) {
    std::printf("\n=== Per-Component GPU Profile Breakdown ===\n");
    std::vector<std::uint32_t> pf_toks(2048U);
    for (std::uint32_t i = 0U; i < 2048U; ++i) pf_toks[i] = 100U + (i * 131U) % 50000U;
    eng.reset();
    (void)eng.prefill(pf_toks, true);
    eng.reset();
    const auto pp = eng.profile_prefill(pf_toks);
    const double psum = pp.embed_norm_ms + pp.mamba_proj_ms + pp.mamba_chunk_ms +
                        pp.attn_proj_ms + pp.attn_fa_ms + pp.moe_shared_ms +
                        pp.moe_router_bucket_ms + pp.moe_routed_gemm_ms +
                        pp.moe_act_add_ms + pp.lm_head_ms;
    std::printf("Prefill %u tokens (sum=%.2f ms, wall=%.2f ms):\n", pp.tokens, psum, pp.total_wall_ms);
    auto pr = [&](const char* name, double ms) {
        std::printf("  %-24s %7.2f ms (%5.1f%%)\n", name, ms, psum > 0.0 ? (100.0 * ms / psum) : 0.0);
    };
    pr("embed+rmsnorm", pp.embed_norm_ms);
    pr("mamba_proj (in+out)", pp.mamba_proj_ms);
    pr("mamba_chunk_ssd", pp.mamba_chunk_ms);
    pr("attn_proj (qkv+o)", pp.attn_proj_ms);
    pr("attn_fa_wide", pp.attn_fa_ms);
    pr("moe_shared (up+act+dn)", pp.moe_shared_ms);
    pr("moe_router+host_bucket", pp.moe_router_bucket_ms);
    pr("moe_routed_gemms (u+d)", pp.moe_routed_gemm_ms);
    pr("moe_act+weighted_add", pp.moe_act_add_ms);
    pr("lm_head+argmax", pp.lm_head_ms);

    // Decode C=1 profile at ctx=128..144
    std::vector<std::uint32_t> prompt(128U);
    for (std::uint32_t i = 0U; i < 128U; ++i) prompt[i] = 200U + (i * 37U) % 20000U;
    eng.reset();
    (void)eng.prefill(prompt, true);
    const auto dp = eng.profile_decode(16U);
    const double dsum = dp.total_gpu_ms;
    std::printf("\nDecode C=1 averaged over %u steps (GPU sum=%.3f ms -> %.1f tok/s ceiling):\n",
                dp.steps_averaged, dsum, dsum > 0.0 ? 1000.0 / dsum : 0.0);
    auto dr = [&](const char* name, double ms) {
        std::printf("  %-24s %7.3f ms (%5.1f%%)\n", name, ms, dsum > 0.0 ? (100.0 * ms / dsum) : 0.0);
    };
    dr("embed", dp.embed_ms);
    dr("rmsnorm (53x)", dp.rmsnorm_ms);
    dr("mamba_in_proj (23x)", dp.mamba_in_proj_ms);
    dr("mamba_ssm_core (23x)", dp.mamba_ssm_core_ms);
    dr("mamba_out_proj (23x)", dp.mamba_out_proj_ms);
    dr("attn_qkv_proj (6x)", dp.attn_qkv_proj_ms);
    dr("attn_kv+gqa (6x)", dp.attn_kv_gqa_ms);
    dr("attn_o_proj (6x)", dp.attn_o_proj_ms);
    dr("moe_router+topk (23x)", dp.moe_router_ms);
    dr("moe_shared (23x)", dp.moe_shared_ms);
    dr("moe_routed_up (23x)", dp.moe_routed_up_ms);
    dr("moe_routed_down (23x)", dp.moe_routed_down_ms);
    dr("lm_head (1x)", dp.lm_head_ms);
    dr("argmax (1x)", dp.argmax_ms);
}

void print_usage() {
    std::printf(
        "Usage: strix-cuda-nemotron-cascade3 [options]\n"
        "  --model-dir <DIR>         Path to Nemotron-Labs-Cascade-3-30B-A3B safetensors directory\n"
        "  --device <N>              CUDA device index (default: 0)\n"
        "  --prompt-ids <CSV>        Comma-separated prompt token IDs\n"
        "  --text <STR>              Prompt text (encoded with model_dir/tokenizer.json)\n"
        "  --max-new-tokens <N>      Greedy tokens to generate (default: 64)\n"
        "  --max-positions <N>       KV cache capacity (default: 16384)\n"
        "  --max-prefill-chunk <N>   Max tokens per prefill chunk (default: 2048)\n"
        "  --quant <MODE>            In-memory weight quant: bf16 (default) | fp8 | w4 | nvfp4\n"
        "  --profile <NAME>          Alias for --quant: exact (bf16) | fast (fp8) | turbo (nvfp4)\n"
        "  --lm-head-quant <MODE>    LM head quant: auto (default) | bf16 | fp8 | nvfp4\n"
        "  --dump-logits <PATH>      Save post-prefill FP32 logits binary file for parity comparison\n"
        "  --compare-logits <PATH>   Compare post-prefill FP32 logits against saved reference binary\n"
        "  --no-graph                Disable CUDA Graph capture for C=1 decode\n"
        "  --bench                   Run prefill (512/2K/8K) and C=1 decode (eager vs graph) benchmarks\n"
        "  --profile-breakdown       Print per-component CUDA event breakdown for prefill 2K and decode C=1\n"
        "  --parity-test             Run synthetic 3-layer micro-shape parity test against FP32 CPU oracle\n"
        "  --quiet                   Suppress load progress logs\n");
}

}  // namespace

int main(int argc, char** argv) try {
    std::filesystem::path model_dir;
    std::filesystem::path dump_logits_path;
    std::filesystem::path compare_logits_path;
    std::string prompt_ids_csv;
    std::string prompt_text;
    std::uint32_t max_new_tokens = 64U;
    c3::CudaEngineOptions opts{};
    bool run_bench = false;
    bool run_profile = false;
    bool run_parity = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto next = [&]() -> std::string_view {
            if (++i >= argc) throw std::invalid_argument("missing value for " + std::string(arg));
            return argv[i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg == "--model-dir") {
            model_dir = next();
        } else if (arg == "--device") {
            opts.device_index = std::stoi(std::string(next()));
        } else if (arg == "--prompt-ids") {
            prompt_ids_csv = std::string(next());
        } else if (arg == "--text") {
            prompt_text = std::string(next());
        } else if (arg == "--max-new-tokens") {
            max_new_tokens = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        } else if (arg == "--max-positions") {
            opts.max_positions = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        } else if (arg == "--max-prefill-chunk") {
            opts.max_prefill_chunk = static_cast<std::uint32_t>(std::stoul(std::string(next())));
        } else if (arg == "--quant" || arg == "--profile") {
            opts.quant = parse_quant_arg(next());
        } else if (arg == "--lm-head-quant") {
            opts.lm_head_quant = parse_lm_head_quant_arg(next());
        } else if (arg == "--dump-logits") {
            dump_logits_path = next();
        } else if (arg == "--compare-logits") {
            compare_logits_path = next();
        } else if (arg == "--no-graph") {
            opts.use_cuda_graph = false;
        } else if (arg == "--bench") {
            run_bench = true;
        } else if (arg == "--profile-breakdown") {
            run_profile = true;
        } else if (arg == "--parity-test") {
            run_parity = true;
        } else if (arg == "--quiet") {
            opts.quiet = true;
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }

    if (run_parity) {
        const int rc = run_micro_parity_test(opts.device_index);
        if (rc != 0 || model_dir.empty()) return rc;
    }

    if (model_dir.empty()) {
        print_usage();
        return 2;
    }

    SimpleHfByteBpe tok;
    const auto tok_path = model_dir / "tokenizer.json";
    if (std::filesystem::exists(tok_path)) {
        if (!opts.quiet) std::fprintf(stderr, "[cascade3] loading tokenizer: %s\n", tok_path.string().c_str());
        (void)tok.load(tok_path);
    }

    auto engine = c3::CudaEngine::load_safetensors(model_dir, opts);

    // Run greedy generation if prompt provided (or default prompt if not bench-only).
    std::vector<std::uint32_t> prompt_ids;
    if (!prompt_ids_csv.empty()) {
        prompt_ids = parse_csv_u32(prompt_ids_csv);
    } else if (!prompt_text.empty()) {
        if (!tok.loaded()) throw std::runtime_error("--text requested but tokenizer.json could not be loaded");
        prompt_ids = tok.encode(prompt_text);
    } else if (!run_bench && !run_profile) {
        // Default prompt when neither --prompt-ids, --text, nor --bench is given
        if (tok.loaded()) {
            prompt_ids = tok.encode("The capital of France is");
        } else {
            prompt_ids = {1U};
        }
    }

    if (!prompt_ids.empty()) {
        std::printf("\n=== Greedy Generation (%zu prompt tokens, max_new=%u, graph=%s) ===\n",
                    prompt_ids.size(), max_new_tokens, opts.use_cuda_graph ? "ON" : "OFF");
        std::printf("Prompt IDs:");
        for (std::size_t i = 0U; i < prompt_ids.size(); ++i) std::printf("%s%u", i ? "," : " ", prompt_ids[i]);
        std::printf("\n");
        if (tok.loaded()) {
            std::printf("Prompt text: %s\n", tok.decode(prompt_ids).c_str());
        }

        const auto t_pf0 = std::chrono::steady_clock::now();
        std::uint32_t next_tok = engine->prefill(prompt_ids, true);
        const double pf_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();

        std::vector<float> logits(engine->config().vocab);
        engine->copy_last_logits(logits);
        float mn = 0.0f, mx = 0.0f;
        if (!check_finite_logits(logits, mn, mx)) {
            throw std::runtime_error("Non-finite logits after prefill!");
        }
        if (!dump_logits_path.empty()) {
            std::ofstream out(dump_logits_path, std::ios::binary);
            if (!out) throw std::runtime_error("cannot write --dump-logits: " + dump_logits_path.string());
            out.write(reinterpret_cast<const char*>(logits.data()),
                      static_cast<std::streamsize>(logits.size() * sizeof(float)));
        }
        if (!compare_logits_path.empty()) {
            std::ifstream in(compare_logits_path, std::ios::binary);
            if (!in) throw std::runtime_error("cannot read --compare-logits: " + compare_logits_path.string());
            std::vector<float> ref_logits(logits.size());
            in.read(reinterpret_cast<char*>(ref_logits.data()),
                    static_cast<std::streamsize>(ref_logits.size() * sizeof(float)));
            const double cos = cosine_similarity(ref_logits, logits);
            float max_d = 0.0f;
            for (std::size_t i = 0U; i < logits.size(); ++i) {
                max_d = std::max(max_d, std::fabs(ref_logits[i] - logits[i]));
            }
            const std::uint32_t ref_top1 = argmax_vec(ref_logits);
            const std::uint32_t cur_top1 = argmax_vec(logits);
            std::printf("Parity vs reference logits: cosine=%.6f | max_abs_diff=%.4f | top1=%u vs ref=%u (%s)\n",
                        cos, max_d, cur_top1, ref_top1, (cur_top1 == ref_top1) ? "MATCH" : "DIFF");
        }

        std::vector<std::uint32_t> generated;
        generated.reserve(max_new_tokens);
        generated.push_back(next_tok);

        const auto t_dec0 = std::chrono::steady_clock::now();
        for (std::uint32_t step = 1U; step < max_new_tokens; ++step) {
            if (next_tok == 11U || next_tok == 2U) break;  // <|im_end|> or </s>
            next_tok = engine->decode_step(next_tok, true);
            generated.push_back(next_tok);
        }
        const double dec_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();

        engine->copy_last_logits(logits);
        if (!check_finite_logits(logits, mn, mx)) {
            throw std::runtime_error("Non-finite logits after decode!");
        }

        std::printf("Generated IDs:");
        for (std::size_t i = 0U; i < generated.size(); ++i) std::printf("%s%u", i ? "," : " ", generated[i]);
        std::printf("\n");
        if (tok.loaded()) {
            std::printf("Generated text:\n%s\n", tok.decode(generated).c_str());
        }
        const std::size_t dec_steps = generated.size() > 1U ? (generated.size() - 1U) : 0U;
        std::printf("Timing: prefill=%.2f ms (%zu tok), decode=%.2f ms (%zu steps, %.2f tok/s), logits=[%.2f, %.2f] finite=YES\n",
                    pf_ms, prompt_ids.size(), dec_ms, dec_steps,
                    dec_steps > 0U ? (static_cast<double>(dec_steps) / (dec_ms * 1e-3)) : 0.0, mn, mx);
    }

    if (run_bench) {
        run_benchmarks(*engine);
    }
    if (run_profile) {
        print_profile_breakdown(*engine);
    }

    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "strix-cuda-nemotron-cascade3 error: %s\n", e.what());
    return 1;
}
