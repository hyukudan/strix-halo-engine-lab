#include "strix/tinyasr/transducer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>

namespace strix::tinyasr {

namespace {

float log_sum_exp(float a, float b) noexcept {
    if (a == -std::numeric_limits<float>::infinity()) return b;
    if (b == -std::numeric_limits<float>::infinity()) return a;
    if (a > b) return a + std::log1p(std::exp(b - a));
    return b + std::log1p(std::exp(a - b));
}

float compute_lse_subset(const float* logits, const std::vector<int32_t>& allowed) noexcept {
    if (allowed.empty()) return 0.0f;
    float mx = logits[allowed[0]];
    for (size_t i = 1; i < allowed.size(); ++i) {
        const float v = logits[allowed[i]];
        if (v > mx) mx = v;
    }
    float sum = 0.0f;
    for (int32_t id : allowed) {
        sum += std::exp(logits[id] - mx);
    }
    return mx + std::log(std::max(sum, 1e-30f));
}

// 2-token predictor context cache (P1 #13)
class DecProjContextCache {
public:
    const std::vector<float>& get(
        const TinyAsrWeights& weights,
        const int32_t* context,
        int32_t ctx_size) {
        const uint64_t key = make_key(context, ctx_size);
        auto it = cache_.find(key);
        if (it != cache_.end()) {
            return it->second;
        }
        std::vector<float> pred_out;
        predictor_forward(weights.predictor, context, pred_out);
        std::vector<float> dec_proj(static_cast<size_t>(weights.joiner.decoder_proj.out_dim));
        linear_forward(pred_out.data(), 1, weights.joiner.decoder_proj, dec_proj.data());
        auto res = cache_.emplace(key, std::move(dec_proj));
        return res.first->second;
    }

private:
    static uint64_t make_key(const int32_t* ctx, int32_t ctx_size) noexcept {
        if (ctx_size == 2) {
            const uint64_t a = static_cast<uint32_t>(ctx[0]);
            const uint64_t b = static_cast<uint32_t>(ctx[1]);
            return (a << 32) | b;
        }
        uint64_t h = 1469598103934665603ULL;
        for (int32_t i = 0; i < ctx_size; ++i) {
            h ^= static_cast<uint32_t>(ctx[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }

    std::unordered_map<uint64_t, std::vector<float>> cache_;
};

void update_predictor_cache(
    const TinyAsrWeights& weights,
    PredictorCache& pcache) {
    predictor_forward(weights.predictor, pcache.context.data(), pcache.last_pred_out);
    pcache.last_dec_proj.resize(static_cast<size_t>(weights.joiner.decoder_proj.out_dim));
    linear_forward(pcache.last_pred_out.data(), 1, weights.joiner.decoder_proj, pcache.last_dec_proj.data());
    pcache.valid = true;
}

void push_context_token(std::vector<int32_t>& ctx, int32_t tok) noexcept {
    if (ctx.empty()) return;
    for (size_t i = 0; i + 1 < ctx.size(); ++i) {
        ctx[i] = ctx[i + 1];
    }
    ctx.back() = tok;
}

void compute_enc_projected(
    const TinyAsrWeights& weights,
    const std::vector<float>& enc_out,
    int64_t enc_frames,
    std::vector<float>& enc_proj) {
    enc_proj.resize(static_cast<size_t>(enc_frames * weights.joiner.encoder_proj.out_dim));
    linear_forward(enc_out.data(), enc_frames, weights.joiner.encoder_proj, enc_proj.data());
}

// Compute joiner logits ONLY for allowed token rows (shared + en + lang).
void joiner_logits_allowed_inplace(
    const JoinerWeights& weights,
    const float* enc_proj,
    const float* dec_proj,
    const std::vector<int32_t>& allowed,
    std::vector<float>& hidden_buf,
    std::vector<float>& logits_buf) {
    const int32_t J = weights.encoder_proj.out_dim;
    const int32_t V = weights.output_linear.out_dim;
    hidden_buf.resize(static_cast<size_t>(J));
    for (int32_t j = 0; j < J; ++j) {
        hidden_buf[static_cast<size_t>(j)] = std::tanh(enc_proj[j] + dec_proj[j]);
    }
    logits_buf.resize(static_cast<size_t>(V));
    const bool has_bias = !weights.output_linear.bias.empty();
    for (int32_t o : allowed) {
        const float* wr = weights.output_linear.weight.data() + static_cast<size_t>(o * J);
        float acc = has_bias ? weights.output_linear.bias[static_cast<size_t>(o)] : 0.0f;
        for (int32_t j = 0; j < J; ++j) {
            acc += hidden_buf[static_cast<size_t>(j)] * wr[j];
        }
        logits_buf[static_cast<size_t>(o)] = acc;
    }
}

std::vector<int32_t> get_allowed_ids(const TinyAsrWeights& weights, int32_t lang_idx) {
    const int32_t V = weights.joiner.output_linear.out_dim;
    if (lang_idx >= 0 && weights.vocab.size() == static_cast<size_t>(V)) {
        return weights.vocab.allowed_token_ids_for_lang(lang_idx);
    }
    std::vector<int32_t> ids(static_cast<size_t>(V));
    for (int32_t i = 0; i < V; ++i) ids[static_cast<size_t>(i)] = i;
    return ids;
}

} // namespace

// ---------------------------------------------------------------------------
// Caches
// ---------------------------------------------------------------------------

void PredictorCache::reset(int32_t context_size, int32_t blank_id) {
    const size_t k = static_cast<size_t>(std::max(1, context_size));
    context.assign(k, -1);
    context[k - 1] = blank_id;
    last_pred_out.clear();
    last_dec_proj.clear();
    valid = false;
}

void GreedyStreamState::init(const TinyAsrModelConfig& cfg, int64_t left_context) {
    encoder.init(cfg, left_context);
    predictor.reset(cfg.context_size, cfg.blank_id);
    frames_decoded = 0;
    tokens.clear();
    token_stamps.clear();
}

void GreedyStreamState::reset(const TinyAsrModelConfig& cfg) {
    encoder.reset();
    predictor.reset(cfg.context_size, cfg.blank_id);
    frames_decoded = 0;
    tokens.clear();
    token_stamps.clear();
}

// ---------------------------------------------------------------------------
// Stateless grouped-conv predictor & additive tanh joiner
// ---------------------------------------------------------------------------

void predictor_forward(
    const PredictorWeights& weights,
    const int32_t* context,
    std::vector<float>& pred_out) {
    const int32_t D = weights.decoder_dim;
    const int32_t K = weights.context_size;
    pred_out.assign(static_cast<size_t>(D), 0.0f);

    if (!context || D <= 0 || K <= 0) return;

    // Gather embeddings: negative token IDs produce ZERO embedding (matching decoder.py).
    std::vector<float> embs(static_cast<size_t>(K * D), 0.0f);
    for (int32_t k = 0; k < K; ++k) {
        const int32_t tok = context[k];
        if (tok >= 0 && tok < weights.vocab_size) {
            const float* src = weights.embedding.data() + static_cast<size_t>(tok * D);
            std::copy(src, src + D, embs.data() + static_cast<size_t>(k * D));
        }
    }

    // Grouped 1D conv: weight shape [out_ch, in_ch/groups, K]
    // For zipformer_v9a: [512, 4, 2] -> 128 groups of 4 channels.
    const int32_t groups = std::max(1, weights.conv.groups);
    const int32_t ic_per_g = std::max(1, D / groups);
    const int32_t oc_per_g = std::max(1, weights.conv.out_ch / groups);
    const int32_t conv_k = weights.conv.kernel;

    std::vector<float> conv_out(static_cast<size_t>(D), 0.0f);
    for (int32_t oc = 0; oc < D; ++oc) {
        const int32_t g = oc / oc_per_g;
        const int32_t ic_begin = g * ic_per_g;
        float acc = weights.conv.bias.empty() ? 0.0f : weights.conv.bias[static_cast<size_t>(oc)];
        const float* w_oc = weights.conv.weight.data() + static_cast<size_t>(oc * ic_per_g * conv_k);

        for (int32_t icg = 0; icg < ic_per_g; ++icg) {
            const int32_t ic = ic_begin + icg;
            const float* w_ic = w_oc + static_cast<size_t>(icg * conv_k);
            for (int32_t k = 0; k < K && k < conv_k; ++k) {
                acc += embs[static_cast<size_t>(k * D + ic)] * w_ic[k];
            }
        }
        // ReLU activation matching stateless Zipformer2 decoder
        conv_out[static_cast<size_t>(oc)] = acc > 0.0f ? acc : 0.0f;
    }

    if (!weights.proj.weight.empty()) {
        pred_out.resize(static_cast<size_t>(weights.proj.out_dim));
        linear_forward(conv_out.data(), 1, weights.proj, pred_out.data());
    } else {
        pred_out.swap(conv_out);
    }
}

void joiner_logits_from_projected(
    const JoinerWeights& weights,
    const float* enc_proj,
    const float* dec_proj,
    std::vector<float>& logits) {
    const int32_t J = weights.encoder_proj.out_dim;
    std::vector<float> hidden(static_cast<size_t>(J));
    for (int32_t j = 0; j < J; ++j) {
        hidden[static_cast<size_t>(j)] = std::tanh(enc_proj[j] + dec_proj[j]);
    }
    logits.resize(static_cast<size_t>(weights.output_linear.out_dim));
    linear_forward(hidden.data(), 1, weights.output_linear, logits.data());
}

void joiner_forward(
    const JoinerWeights& weights,
    const float* enc_frame,
    const float* pred_out,
    std::vector<float>& logits) {
    std::vector<float> enc_proj(static_cast<size_t>(weights.encoder_proj.out_dim));
    std::vector<float> dec_proj(static_cast<size_t>(weights.decoder_proj.out_dim));
    linear_forward(enc_frame, 1, weights.encoder_proj, enc_proj.data());
    linear_forward(pred_out, 1, weights.decoder_proj, dec_proj.data());
    joiner_logits_from_projected(weights, enc_proj.data(), dec_proj.data(), logits);
}

// ---------------------------------------------------------------------------
// Word timestamps (no "tok" hack; skips blank & special tokens including <eou>)
// ---------------------------------------------------------------------------

std::vector<WordTimestamp> build_word_timestamps(
    const std::vector<TokenStamp>& stamps,
    const TokenizerVocab& vocab) {
    std::vector<WordTimestamp> words;
    const std::string sp_mark = "\xE2\x96\x81"; // U+2581 '▁'

    WordTimestamp cur;
    bool in_word = false;
    float logp_sum = 0.0f;
    int32_t tok_count = 0;

    auto flush_word = [&]() {
        if (!in_word || cur.word.empty()) return;
        cur.confidence = std::exp(logp_sum / static_cast<float>(std::max(1, tok_count)));
        words.push_back(cur);
        cur = WordTimestamp{};
        in_word = false;
        logp_sum = 0.0f;
        tok_count = 0;
    };

    for (const auto& st : stamps) {
        if (vocab.is_special_token(st.token_id)) continue;
        std::string piece = vocab.id_to_string(st.token_id);
        if (piece.empty()) continue;

        const bool starts_with_sp = (piece.rfind(sp_mark, 0) == 0);
        if (starts_with_sp) {
            flush_word();
            piece.erase(0, sp_mark.size());
        } else if (!piece.empty() && piece[0] == ' ') {
            flush_word();
            piece.erase(0, 1);
        }

        if (piece.empty()) continue;

        if (!in_word) {
            cur.word = piece;
            cur.start_ms = st.start_ms;
            cur.end_ms = st.end_ms;
            logp_sum = st.log_prob;
            tok_count = 1;
            in_word = true;
        } else {
            cur.word += piece;
            cur.end_ms = std::max(cur.end_ms, st.end_ms);
            logp_sum += st.log_prob;
            tok_count += 1;
        }
    }
    flush_word();
    return words;
}

// ---------------------------------------------------------------------------
// P1 #13: Fast streaming & offline greedy decode
// - Skips log_softmax on blanks (pure argmax over allowed language rows)
// - Scores only allowed language rows (shared + en + lang)
// - Uses 2-token predictor context cache
// ---------------------------------------------------------------------------

TranscriptSegment greedy_decode_chunk(
    const TinyAsrWeights& weights,
    const float* mel_frames,
    int64_t num_frames,
    GreedyStreamState& state,
    int32_t max_sym_per_frame,
    int32_t lang_idx) {
    TranscriptSegment seg;
    if (!mel_frames || num_frames <= 0) return seg;

    std::vector<float> enc_out;
    int64_t enc_frames = 0;
    encoder_forward(weights, mel_frames, num_frames, &state.encoder, enc_out, enc_frames, std::max(0, lang_idx));
    if (enc_frames <= 0) return seg;

    std::vector<float> enc_proj;
    compute_enc_projected(weights, enc_out, enc_frames, enc_proj);

    if (!state.predictor.valid) {
        update_predictor_cache(weights, state.predictor);
    }

    const int32_t J = weights.joiner.encoder_proj.out_dim;
    const int32_t blank = weights.config.blank_id;
    const float frame_ms = weights.config.encoder_frame_ms();
    const std::vector<int32_t> allowed = get_allowed_ids(weights, lang_idx);
    if (allowed.empty()) return seg;

    DecProjContextCache pcache;
    seg.start_ms = static_cast<int64_t>(std::llround(static_cast<double>(state.frames_decoded) * frame_ms));
    std::vector<float> hidden_buf;
    std::vector<float> logits;

    for (int64_t t = 0; t < enc_frames; ++t) {
        const float* ep = enc_proj.data() + static_cast<size_t>(t * J);
        const int64_t abs_frame = state.frames_decoded + t;

        for (int32_t s = 0; s < std::max(1, max_sym_per_frame); ++s) {
            joiner_logits_allowed_inplace(
                weights.joiner, ep, state.predictor.last_dec_proj.data(), allowed, hidden_buf, logits);

            // Pure argmax over allowed language rows — NO log_softmax!
            int32_t best_id = allowed[0];
            float best_val = logits[static_cast<size_t>(best_id)];
            for (size_t i = 1; i < allowed.size(); ++i) {
                const int32_t id = allowed[i];
                const float v = logits[static_cast<size_t>(id)];
                if (v > best_val) {
                    best_val = v;
                    best_id = id;
                }
            }

            if (best_id == blank) {
                break;
            }

            // Compute exact log_prob only for emitted non-blank token
            const float best_lp = best_val - compute_lse_subset(logits.data(), allowed);

            TokenStamp ts;
            ts.token_id = best_id;
            ts.frame = abs_frame;
            ts.start_ms = static_cast<int64_t>(std::llround(static_cast<double>(abs_frame) * frame_ms));
            ts.end_ms = static_cast<int64_t>(std::llround(static_cast<double>(abs_frame + 1) * frame_ms));
            ts.log_prob = best_lp;

            seg.tokens.push_back(best_id);
            seg.token_stamps.push_back(ts);
            seg.score += best_lp;

            state.tokens.push_back(best_id);
            state.token_stamps.push_back(ts);

            push_context_token(state.predictor.context, best_id);
            state.predictor.last_dec_proj = pcache.get(
                weights,
                state.predictor.context.data(),
                static_cast<int32_t>(state.predictor.context.size()));
            state.predictor.valid = true;
        }
    }

    state.frames_decoded += enc_frames;
    seg.end_ms = static_cast<int64_t>(std::llround(static_cast<double>(state.frames_decoded) * frame_ms));
    seg.text = weights.vocab.decode_ids(seg.tokens);
    seg.word_timestamps = build_word_timestamps(seg.token_stamps, weights.vocab);
    return seg;
}

TranscriptSegment greedy_decode_projected(
    const TinyAsrWeights& weights,
    const float* enc_projected,
    int64_t num_frames,
    int32_t max_sym_per_frame,
    float blank_penalty,
    int32_t lang_idx) {
    TranscriptSegment seg;
    if (!enc_projected || num_frames <= 0) return seg;

    const int32_t J = weights.joiner.encoder_proj.out_dim;
    const int32_t blank = weights.config.blank_id;
    const int32_t ctx_size = std::max(1, weights.config.context_size);
    const float frame_ms = weights.config.encoder_frame_ms();
    const std::vector<int32_t> allowed = get_allowed_ids(weights, lang_idx);
    if (allowed.empty()) return seg;

    std::vector<int32_t> context(static_cast<size_t>(ctx_size), -1);
    context[static_cast<size_t>(ctx_size) - 1] = blank;
    DecProjContextCache pcache;
    const std::vector<float>* dec_proj = &pcache.get(weights, context.data(), ctx_size);

    seg.start_ms = 0;
    seg.end_ms = static_cast<int64_t>(std::llround(static_cast<double>(num_frames) * frame_ms));
    std::vector<float> hidden_buf;
    std::vector<float> logits;

    for (int64_t t = 0; t < num_frames; ++t) {
        const float* ep = enc_projected + static_cast<size_t>(t * J);
        for (int32_t s = 0; s < std::max(1, max_sym_per_frame); ++s) {
            joiner_logits_allowed_inplace(weights.joiner, ep, dec_proj->data(), allowed, hidden_buf, logits);
            if (blank >= 0 && static_cast<size_t>(blank) < logits.size()) {
                logits[static_cast<size_t>(blank)] -= blank_penalty;
            }

            // Pure argmax over allowed language rows — NO log_softmax!
            int32_t best_id = allowed[0];
            float best_val = logits[static_cast<size_t>(best_id)];
            for (size_t i = 1; i < allowed.size(); ++i) {
                const int32_t id = allowed[i];
                const float v = logits[static_cast<size_t>(id)];
                if (v > best_val) {
                    best_val = v;
                    best_id = id;
                }
            }
            if (best_id == blank) break;

            const float best_lp = best_val - compute_lse_subset(logits.data(), allowed);

            TokenStamp ts;
            ts.token_id = best_id;
            ts.frame = t;
            ts.start_ms = static_cast<int64_t>(std::llround(static_cast<double>(t) * frame_ms));
            ts.end_ms = static_cast<int64_t>(std::llround(static_cast<double>(t + 1) * frame_ms));
            ts.log_prob = best_lp;

            seg.tokens.push_back(best_id);
            seg.token_stamps.push_back(ts);
            seg.score += best_lp;

            push_context_token(context, best_id);
            dec_proj = &pcache.get(weights, context.data(), ctx_size);
        }
    }

    seg.text = weights.vocab.decode_ids(seg.tokens);
    seg.word_timestamps = build_word_timestamps(seg.token_stamps, weights.vocab);
    return seg;
}

// ---------------------------------------------------------------------------
// P1 #13: Lightweight modified beam search with backpointers
// - Backpointer pool (no full vector copy per candidate!)
// - Masked language rows (shared + en + lang)
// - Predictor cache evaluated ONLY for surviving hypotheses
// ---------------------------------------------------------------------------

TranscriptSegment modified_beam_search_projected(
    const TinyAsrWeights& weights,
    const float* enc_projected,
    int64_t num_frames,
    const BeamSearchConfig& cfg) {
    TranscriptSegment seg;
    if (!enc_projected || num_frames <= 0) return seg;

    const int32_t beam_size = std::max(1, cfg.beam_size);
    const int32_t blank = weights.config.blank_id;
    const int32_t J = weights.joiner.encoder_proj.out_dim;
    const int32_t ctx_size = std::max(1, weights.config.context_size);
    const float frame_ms = weights.config.encoder_frame_ms();
    const std::vector<int32_t> allowed = get_allowed_ids(weights, cfg.lang_idx);
    if (allowed.empty()) return seg;

    struct TokenNode {
        int32_t parent = -1;
        int32_t token_id = 0;
        int64_t frame = 0;
        float log_prob = 0.0f;
    };

    struct Hypothesis {
        int32_t node_id = -1; // index into TokenNode pool (-1 = empty)
        uint64_t hash = 1469598103934665603ULL;
        std::vector<int32_t> context;
        const std::vector<float>* dec_proj = nullptr;
        float log_prob = 0.0f;
    };

    std::vector<TokenNode> pool;
    pool.reserve(static_cast<size_t>(num_frames * beam_size * 2));

    auto same_sequence = [&](int32_t a, int32_t b) -> bool {
        while (a != b && a >= 0 && b >= 0) {
            if (pool[static_cast<size_t>(a)].token_id != pool[static_cast<size_t>(b)].token_id) {
                return false;
            }
            a = pool[static_cast<size_t>(a)].parent;
            b = pool[static_cast<size_t>(b)].parent;
        }
        return a == b;
    };

    DecProjContextCache pcache;
    Hypothesis init;
    init.node_id = -1;
    init.context.assign(static_cast<size_t>(ctx_size), -1);
    init.context[static_cast<size_t>(ctx_size) - 1] = blank;
    init.dec_proj = &pcache.get(weights, init.context.data(), ctx_size);
    init.log_prob = 0.0f;

    std::vector<Hypothesis> active;
    active.push_back(std::move(init));

    std::vector<float> hidden_buf;
    std::vector<float> logits;
    std::vector<std::pair<float, int32_t>> scored;
    scored.reserve(allowed.size());

    struct PendingCand {
        int32_t parent_hyp_idx = 0;
        int32_t tok_id = 0;
        float tok_lp = 0.0f;
        float total_lp = 0.0f;
        uint64_t hash = 0;
        bool is_blank = false;
    };

    for (int64_t t = 0; t < num_frames; ++t) {
        const float* ep = enc_projected + static_cast<size_t>(t * J);
        std::vector<PendingCand> candidates;
        candidates.reserve(active.size() * static_cast<size_t>(beam_size + 1));

        for (size_t hi = 0; hi < active.size(); ++hi) {
            const auto& hyp = active[hi];
            joiner_logits_allowed_inplace(weights.joiner, ep, hyp.dec_proj->data(), allowed, hidden_buf, logits);
            if (blank >= 0 && static_cast<size_t>(blank) < logits.size()) {
                logits[static_cast<size_t>(blank)] -= cfg.blank_penalty;
            }
            const float lse = compute_lse_subset(logits.data(), allowed);

            scored.clear();
            for (int32_t id : allowed) {
                scored.emplace_back(logits[static_cast<size_t>(id)] - lse, id);
            }
            const size_t k = std::min(scored.size(), static_cast<size_t>(beam_size + 1));
            std::partial_sort(
                scored.begin(),
                scored.begin() + static_cast<ptrdiff_t>(k),
                scored.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });

            for (size_t i = 0; i < k; ++i) {
                const float tok_lp = scored[i].first;
                const int32_t tok_id = scored[i].second;
                const bool is_blank = (tok_id == blank);
                uint64_t h = hyp.hash;
                if (!is_blank) {
                    h ^= static_cast<uint32_t>(tok_id);
                    h *= 1099511628211ULL;
                }
                candidates.push_back(PendingCand{
                    static_cast<int32_t>(hi),
                    tok_id,
                    tok_lp,
                    hyp.log_prob + tok_lp,
                    h,
                    is_blank,
                });
            }
        }

        // Merge duplicate token sequences before pruning
        std::vector<Hypothesis> next_hyps;
        next_hyps.reserve(candidates.size());
        std::unordered_multimap<uint64_t, size_t> hash_to_idx;
        hash_to_idx.reserve(candidates.size());

        for (const auto& c : candidates) {
            const auto& parent = active[static_cast<size_t>(c.parent_hyp_idx)];
            auto range = hash_to_idx.equal_range(c.hash);
            bool merged = false;
            for (auto it = range.first; it != range.second; ++it) {
                Hypothesis& existing = next_hyps[it->second];
                const int32_t ex_parent = (existing.node_id >= 0) ? pool[static_cast<size_t>(existing.node_id)].parent : -1;
                bool match = false;
                if (c.is_blank) {
                    match = same_sequence(parent.node_id, existing.node_id);
                } else if (existing.node_id >= 0 && pool[static_cast<size_t>(existing.node_id)].token_id == c.tok_id) {
                    match = same_sequence(parent.node_id, ex_parent);
                }
                if (match) {
                    if (cfg.merge_same_tokens) {
                        const bool take_new = c.total_lp > existing.log_prob;
                        existing.log_prob = log_sum_exp(existing.log_prob, c.total_lp);
                        if (take_new && !c.is_blank) {
                            pool.push_back(TokenNode{parent.node_id, c.tok_id, t, c.tok_lp});
                            existing.node_id = static_cast<int32_t>(pool.size() - 1);
                        }
                    } else if (c.total_lp > existing.log_prob) {
                        existing.log_prob = c.total_lp;
                        if (!c.is_blank) {
                            pool.push_back(TokenNode{parent.node_id, c.tok_id, t, c.tok_lp});
                            existing.node_id = static_cast<int32_t>(pool.size() - 1);
                        } else {
                            existing.node_id = parent.node_id;
                        }
                    }
                    merged = true;
                    break;
                }
            }
            if (!merged) {
                Hypothesis nh;
                nh.hash = c.hash;
                nh.log_prob = c.total_lp;
                nh.context = parent.context;
                if (c.is_blank) {
                    nh.node_id = parent.node_id;
                    nh.dec_proj = parent.dec_proj;
                } else {
                    pool.push_back(TokenNode{parent.node_id, c.tok_id, t, c.tok_lp});
                    nh.node_id = static_cast<int32_t>(pool.size() - 1);
                    push_context_token(nh.context, c.tok_id);
                    nh.dec_proj = nullptr; // defer predictor eval until after pruning!
                }
                hash_to_idx.emplace(c.hash, next_hyps.size());
                next_hyps.push_back(std::move(nh));
            }
        }

        // Prune to beam_size
        std::sort(next_hyps.begin(), next_hyps.end(), [](const Hypothesis& a, const Hypothesis& b) {
            return a.log_prob > b.log_prob;
        });
        if (static_cast<int32_t>(next_hyps.size()) > beam_size) {
            next_hyps.resize(static_cast<size_t>(beam_size));
        }

        // Evaluate predictor ONLY for surviving hypotheses (cached by context!)
        for (auto& nh : next_hyps) {
            if (nh.dec_proj == nullptr) {
                nh.dec_proj = &pcache.get(weights, nh.context.data(), ctx_size);
            }
        }

        active = std::move(next_hyps);
    }

    seg.start_ms = 0;
    seg.end_ms = static_cast<int64_t>(std::llround(static_cast<double>(num_frames) * frame_ms));
    if (!active.empty()) {
        seg.score = active[0].log_prob;
        int32_t cur = active[0].node_id;
        while (cur >= 0) {
            const TokenNode& n = pool[static_cast<size_t>(cur)];
            TokenStamp ts;
            ts.token_id = n.token_id;
            ts.frame = n.frame;
            ts.start_ms = static_cast<int64_t>(std::llround(static_cast<double>(n.frame) * frame_ms));
            ts.end_ms = static_cast<int64_t>(std::llround(static_cast<double>(n.frame + 1) * frame_ms));
            ts.log_prob = n.log_prob;
            seg.tokens.push_back(n.token_id);
            seg.token_stamps.push_back(ts);
            cur = n.parent;
        }
        std::reverse(seg.tokens.begin(), seg.tokens.end());
        std::reverse(seg.token_stamps.begin(), seg.token_stamps.end());
        seg.text = weights.vocab.decode_ids(seg.tokens);
        seg.word_timestamps = build_word_timestamps(seg.token_stamps, weights.vocab);
    }
    return seg;
}

TranscriptSegment modified_beam_search_decode(
    const TinyAsrWeights& weights,
    const float* mel_frames,
    int64_t num_frames,
    const BeamSearchConfig& cfg) {
    TranscriptSegment seg;
    if (!mel_frames || num_frames <= 0) return seg;

    std::vector<float> enc_out;
    int64_t enc_frames = 0;
    encoder_forward(weights, mel_frames, num_frames, nullptr, enc_out, enc_frames, std::max(0, cfg.lang_idx));
    if (enc_frames <= 0) return seg;

    std::vector<float> enc_proj;
    compute_enc_projected(weights, enc_out, enc_frames, enc_proj);
    return modified_beam_search_projected(weights, enc_proj.data(), enc_frames, cfg);
}

} // namespace strix::tinyasr
