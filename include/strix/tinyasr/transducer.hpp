#pragma once

#include "strix/tinyasr/loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strix::tinyasr {

// ---------------------------------------------------------------------------
// Timestamped transcript outputs
// ---------------------------------------------------------------------------

struct TokenStamp {
    int32_t token_id = 0;
    int64_t frame = 0;
    int64_t start_ms = 0;
    int64_t end_ms = 0;
    float log_prob = 0.0f;
};

struct WordTimestamp {
    std::string word;
    int64_t start_ms = 0;
    int64_t end_ms = 0;
    float confidence = 1.0f;
};

struct TranscriptSegment {
    std::string text;
    int64_t start_ms = 0;
    int64_t end_ms = 0;
    std::vector<int32_t> tokens;
    std::vector<TokenStamp> token_stamps;
    std::vector<WordTimestamp> word_timestamps;
    float score = 0.0f;
};

// ---------------------------------------------------------------------------
// Streaming caches for Zipformer v9a encoder and stateless conv predictor
// ---------------------------------------------------------------------------

struct LayerCache {
    std::vector<float> cached_key;
    std::vector<float> cached_nonlin_attn;
    std::vector<float> cached_val1;
    std::vector<float> cached_val2;
    std::vector<float> cached_conv1;
    std::vector<float> cached_conv2;
    int64_t processed_frames = 0;
};

struct StageCache {
    std::vector<LayerCache> layers;
    std::vector<float> ds_residual;
};

struct EncoderCache {
    std::vector<StageCache> stages;
    int64_t max_left_context = 128;
    int64_t total_input_frames = 0;
    int64_t total_encoder_frames = 0;

    void init(const TinyAsrModelConfig& cfg, int64_t left_context = 128);
    void reset();
};

struct PredictorCache {
    std::vector<int32_t> context;     // [context_size]
    std::vector<float> last_pred_out; // [decoder_dim]
    std::vector<float> last_dec_proj; // [joiner_dim]
    bool valid = false;

    void reset(int32_t context_size, int32_t blank_id);
};

// ---------------------------------------------------------------------------
// Zipformer v9a CPU reference primitives & encoder forward pass
// ---------------------------------------------------------------------------

float silu(float x) noexcept;
float swor(float x) noexcept; // Zipformer2 SwooshR activation
float swol(float x) noexcept; // Zipformer2 SwooshL activation

void bias_norm_forward(
    const float* x,
    int64_t rows,
    int32_t dim,
    const BiasNormWeights& w,
    float eps,
    float* out) noexcept;

void linear_forward(
    const float* x,
    int64_t rows,
    const LinearWeights& w,
    float* out) noexcept;

void encoder_forward(
    const TinyAsrWeights& weights,
    const float* mel_frames,
    int64_t num_frames,
    EncoderCache* cache,
    std::vector<float>& enc_out,
    int64_t& out_frames,
    int32_t lang_idx = 0);

// ---------------------------------------------------------------------------
// Stateless grouped-conv predictor & additive tanh joiner
// ---------------------------------------------------------------------------

void predictor_forward(
    const PredictorWeights& weights,
    const int32_t* context,
    std::vector<float>& pred_out);

void joiner_logits_from_projected(
    const JoinerWeights& weights,
    const float* enc_proj,
    const float* dec_proj,
    std::vector<float>& logits);

void joiner_forward(
    const JoinerWeights& weights,
    const float* enc_frame,
    const float* pred_out,
    std::vector<float>& logits);

// ---------------------------------------------------------------------------
// Word timestamp assembly helper
// ---------------------------------------------------------------------------

std::vector<WordTimestamp> build_word_timestamps(
    const std::vector<TokenStamp>& stamps,
    const TokenizerVocab& vocab);

// ---------------------------------------------------------------------------
// Two-pass decoding (P1 #13 fast CPU decode)
//   1) Fast greedy streaming decode (skip log_softmax, masked lang rows,
//      2-token predictor context cache)
//   2) Lightweight modified beam-search (backpointers, masked lang rows,
//      predictor cache for survivors only)
// ---------------------------------------------------------------------------

struct GreedyStreamState {
    EncoderCache encoder;
    PredictorCache predictor;
    int64_t frames_decoded = 0;
    std::vector<int32_t> tokens;
    std::vector<TokenStamp> token_stamps;

    void init(const TinyAsrModelConfig& cfg, int64_t left_context = 128);
    void reset(const TinyAsrModelConfig& cfg);
};

// Streaming greedy decode on a chunk of mel features [num_frames, num_mel_bins].
TranscriptSegment greedy_decode_chunk(
    const TinyAsrWeights& weights,
    const float* mel_frames,
    int64_t num_frames,
    GreedyStreamState& state,
    int32_t max_sym_per_frame = 3,
    int32_t lang_idx = -1);

// Greedy decode directly from pre-projected encoder frames [num_frames, joiner_dim].
TranscriptSegment greedy_decode_projected(
    const TinyAsrWeights& weights,
    const float* enc_projected,
    int64_t num_frames,
    int32_t max_sym_per_frame = 3,
    float blank_penalty = 0.0f,
    int32_t lang_idx = -1);

struct BeamSearchConfig {
    int32_t beam_size = 4;
    int32_t max_sym_per_frame = 1;
    float blank_penalty = 0.0f;
    bool merge_same_tokens = true;
    int32_t lang_idx = -1; // -1 = all tokens; >= 0 = shared + en + lang mask
};

// Modified beam-search decode directly from pre-projected encoder frames [num_frames, joiner_dim].
TranscriptSegment modified_beam_search_projected(
    const TinyAsrWeights& weights,
    const float* enc_projected,
    int64_t num_frames,
    const BeamSearchConfig& cfg = {});

// Full-context second-pass modified beam-search decode on mel features [num_frames, num_mel_bins].
TranscriptSegment modified_beam_search_decode(
    const TinyAsrWeights& weights,
    const float* mel_frames,
    int64_t num_frames,
    const BeamSearchConfig& cfg = {});

} // namespace strix::tinyasr
