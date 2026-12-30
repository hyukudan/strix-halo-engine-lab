#include "strix/tinyasr/transducer.hpp"

#include <algorithm>
#include <cmath>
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

void log_softmax_inplace(std::vector<float>& logits) noexcept {
    if (logits.empty()) return;
    float mx = logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        mx = std::max(mx, logits[i]);
    }
    float sum = 0.0f;
    for (float v : logits) {
        sum += std::exp(v - mx);
    }
    const float lse = mx + std::log(std::max(sum, 1e-30f));
    for (float& v : logits) {
        v -= lse;
    }
}

std::string tokens_key(const std::vector<int32_t>& tokens) {
    std::string key;
    key.reserve(tokens.size() * 4);
    for (int32_t t : tokens) {
        key.append(reinterpret_cast<const char*>(&t), sizeof(t));
    }
    return key;
}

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

} // namespace

// ---------------------------------------------------------------------------
// Caches
// ---------------------------------------------------------------------------

void PredictorCache::reset(int32_t context_size, int32_t blank_id) {
    context.assign(static_cast<size_t>(std::max(1, context_size)), blank_id);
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
// Stateless conv predictor & additive tanh joiner
// ---------------------------------------------------------------------------

void predictor_forward(
    const PredictorWeights& weights,
    const int32_t* context,
    std::vector<float>& pred_out) {
    const int32_t D = weights.decoder_dim;
    const int32_t K = weights.context_size;
    pred_out.assign(static_cast<size_t>(D), 0.0f);

    if (!context || D <= 0 || K <= 0) return;

    // Depthwise 1D conv over context embeddings
    std::vector<float> conv_out(static_cast<size_t>(D), 0.0f);
    for (int32_t d = 0; d < D; ++d) {
        float acc = weights.conv.bias.empty() ? 0.0f : weights.conv.bias[static_cast<size_t>(d)];
        const float* w_d = weights.conv.weight.data() + static_cast<size_t>(d * weights.conv.kernel);
        for (int32_t k = 0; k < K; ++k) {
            int32_t tok = context[k];
            if (tok < 0 || tok >= weights.vocab_size) tok = 0;
            const float emb = weights.embedding[static_cast<size_t>(tok * D + d)];
            if (k < weights.conv.kernel) {
                acc += emb * w_d[k];
            }
        }
        // ReLU activation matching stateless Zipformer2 decoder
        conv_out[static_cast<size_t>(d)] = acc > 0.0f ? acc : 0.0f;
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
// Word timestamps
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
        if (st.token_id == vocab.blank_id()) continue;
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

        // If vocab pieces are plain words/tokens without SentencePiece markers,
        // keep each standalone piece cleanly grouped if needed.
        if (!starts_with_sp && words.empty() && piece.rfind("tok", 0) == 0) {
            flush_word();
        }
    }
    flush_word();
    return words;
}

// ---------------------------------------------------------------------------
// Fast streaming greedy decode
// ---------------------------------------------------------------------------

TranscriptSegment greedy_decode_chunk(
    const TinyAsrWeights& weights,
    const float* mel_frames,
    int64_t num_frames,
    GreedyStreamState& state,
    int32_t max_sym_per_frame) {
    TranscriptSegment seg;
    if (!mel_frames || num_frames <= 0) return seg;

    std::vector<float> enc_out;
    int64_t enc_frames = 0;
    encoder_forward(weights, mel_frames, num_frames, &state.encoder, enc_out, enc_frames);
    if (enc_frames <= 0) return seg;

    std::vector<float> enc_proj;
    compute_enc_projected(weights, enc_out, enc_frames, enc_proj);

    if (!state.predictor.valid) {
        update_predictor_cache(weights, state.predictor);
    }

    const int32_t J = weights.joiner.encoder_proj.out_dim;
    const int32_t blank = weights.config.blank_id;
    const float frame_ms = weights.config.encoder_frame_ms();

    seg.start_ms = static_cast<int64_t>(std::llround(static_cast<double>(state.frames_decoded) * frame_ms));
    std::vector<float> logits;

    for (int64_t t = 0; t < enc_frames; ++t) {
        const float* ep = enc_proj.data() + static_cast<size_t>(t * J);
        const int64_t abs_frame = state.frames_decoded + t;

        for (int32_t s = 0; s < std::max(1, max_sym_per_frame); ++s) {
            joiner_logits_from_projected(weights.joiner, ep, state.predictor.last_dec_proj.data(), logits);
            log_softmax_inplace(logits);

            int32_t best_id = 0;
            float best_lp = logits[0];
            for (size_t i = 1; i < logits.size(); ++i) {
                if (logits[i] > best_lp) {
                    best_lp = logits[i];
                    best_id = static_cast<int32_t>(i);
                }
            }

            if (best_id == blank) {
                break;
            }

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
            update_predictor_cache(weights, state.predictor);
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
    float blank_penalty) {
    TranscriptSegment seg;
    if (!enc_projected || num_frames <= 0) return seg;

    PredictorCache pcache;
    pcache.reset(weights.config.context_size, weights.config.blank_id);
    update_predictor_cache(weights, pcache);

    const int32_t J = weights.joiner.encoder_proj.out_dim;
    const int32_t blank = weights.config.blank_id;
    const float frame_ms = weights.config.encoder_frame_ms();

    seg.start_ms = 0;
    seg.end_ms = static_cast<int64_t>(std::llround(static_cast<double>(num_frames) * frame_ms));
    std::vector<float> logits;

    for (int64_t t = 0; t < num_frames; ++t) {
        const float* ep = enc_projected + static_cast<size_t>(t * J);
        for (int32_t s = 0; s < std::max(1, max_sym_per_frame); ++s) {
            joiner_logits_from_projected(weights.joiner, ep, pcache.last_dec_proj.data(), logits);
            if (blank >= 0 && static_cast<size_t>(blank) < logits.size()) {
                logits[static_cast<size_t>(blank)] -= blank_penalty;
            }
            log_softmax_inplace(logits);

            int32_t best_id = 0;
            float best_lp = logits[0];
            for (size_t i = 1; i < logits.size(); ++i) {
                if (logits[i] > best_lp) {
                    best_lp = logits[i];
                    best_id = static_cast<int32_t>(i);
                }
            }
            if (best_id == blank) break;

            TokenStamp ts;
            ts.token_id = best_id;
            ts.frame = t;
            ts.start_ms = static_cast<int64_t>(std::llround(static_cast<double>(t) * frame_ms));
            ts.end_ms = static_cast<int64_t>(std::llround(static_cast<double>(t + 1) * frame_ms));
            ts.log_prob = best_lp;

            seg.tokens.push_back(best_id);
            seg.token_stamps.push_back(ts);
            seg.score += best_lp;

            push_context_token(pcache.context, best_id);
            update_predictor_cache(weights, pcache);
        }
    }

    seg.text = weights.vocab.decode_ids(seg.tokens);
    seg.word_timestamps = build_word_timestamps(seg.token_stamps, weights.vocab);
    return seg;
}

// ---------------------------------------------------------------------------
// Modified beam-search second-pass decode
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
    const int32_t ctx_size = weights.config.context_size;
    const float frame_ms = weights.config.encoder_frame_ms();

    struct Hypothesis {
        std::vector<int32_t> tokens;
        std::vector<TokenStamp> stamps;
        std::vector<int32_t> context;
        std::vector<float> dec_proj;
        float log_prob = 0.0f;
    };

    auto eval_dec_proj = [&](const std::vector<int32_t>& context, std::vector<float>& dec_proj) {
        std::vector<float> pred_out;
        predictor_forward(weights.predictor, context.data(), pred_out);
        dec_proj.resize(static_cast<size_t>(weights.joiner.decoder_proj.out_dim));
        linear_forward(pred_out.data(), 1, weights.joiner.decoder_proj, dec_proj.data());
    };

    Hypothesis init;
    init.context.assign(static_cast<size_t>(std::max(1, ctx_size)), blank);
    eval_dec_proj(init.context, init.dec_proj);
    init.log_prob = 0.0f;

    std::vector<Hypothesis> active;
    active.push_back(std::move(init));
    std::vector<float> logits;

    for (int64_t t = 0; t < num_frames; ++t) {
        const float* ep = enc_projected + static_cast<size_t>(t * J);
        std::unordered_map<std::string, Hypothesis> next_map;
        next_map.reserve(static_cast<size_t>(beam_size * 4));

        auto insert_hyp = [&](Hypothesis&& cand) {
            const std::string key = tokens_key(cand.tokens);
            auto it = next_map.find(key);
            if (it == next_map.end()) {
                next_map.emplace(key, std::move(cand));
            } else if (cfg.merge_same_tokens) {
                const bool take_stamps = cand.log_prob > it->second.log_prob;
                it->second.log_prob = log_sum_exp(it->second.log_prob, cand.log_prob);
                if (take_stamps) {
                    it->second.stamps = std::move(cand.stamps);
                }
            } else if (cand.log_prob > it->second.log_prob) {
                it->second = std::move(cand);
            }
        };

        for (const auto& hyp : active) {
            joiner_logits_from_projected(weights.joiner, ep, hyp.dec_proj.data(), logits);
            if (blank >= 0 && static_cast<size_t>(blank) < logits.size()) {
                logits[static_cast<size_t>(blank)] -= cfg.blank_penalty;
            }
            log_softmax_inplace(logits);

            // Top-K candidate tokens for this hypothesis
            std::vector<std::pair<float, int32_t>> scored;
            scored.reserve(logits.size());
            for (size_t i = 0; i < logits.size(); ++i) {
                scored.emplace_back(logits[i], static_cast<int32_t>(i));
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

                Hypothesis cand;
                cand.tokens = hyp.tokens;
                cand.stamps = hyp.stamps;
                cand.context = hyp.context;
                cand.log_prob = hyp.log_prob + tok_lp;

                if (tok_id == blank) {
                    cand.dec_proj = hyp.dec_proj;
                } else {
                    cand.tokens.push_back(tok_id);
                    TokenStamp ts;
                    ts.token_id = tok_id;
                    ts.frame = t;
                    ts.start_ms = static_cast<int64_t>(std::llround(static_cast<double>(t) * frame_ms));
                    ts.end_ms = static_cast<int64_t>(std::llround(static_cast<double>(t + 1) * frame_ms));
                    ts.log_prob = tok_lp;
                    cand.stamps.push_back(ts);
                    push_context_token(cand.context, tok_id);
                    eval_dec_proj(cand.context, cand.dec_proj);
                }
                insert_hyp(std::move(cand));
            }
        }

        active.clear();
        active.reserve(next_map.size());
        for (auto& kv : next_map) {
            active.push_back(std::move(kv.second));
        }
        std::sort(active.begin(), active.end(), [](const Hypothesis& a, const Hypothesis& b) {
            return a.log_prob > b.log_prob;
        });
        if (static_cast<int32_t>(active.size()) > beam_size) {
            active.resize(static_cast<size_t>(beam_size));
        }
    }

    seg.start_ms = 0;
    seg.end_ms = static_cast<int64_t>(std::llround(static_cast<double>(num_frames) * frame_ms));
    if (!active.empty()) {
        seg.tokens = std::move(active[0].tokens);
        seg.token_stamps = std::move(active[0].stamps);
        seg.score = active[0].log_prob;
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
    encoder_forward(weights, mel_frames, num_frames, nullptr, enc_out, enc_frames);
    if (enc_frames <= 0) return seg;

    std::vector<float> enc_proj;
    compute_enc_projected(weights, enc_out, enc_frames, enc_proj);
    return modified_beam_search_projected(weights, enc_proj.data(), enc_frames, cfg);
}

} // namespace strix::tinyasr
