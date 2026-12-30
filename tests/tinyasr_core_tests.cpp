#include "strix/tinyasr/loader.hpp"
#include "strix/tinyasr/transducer.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace strix::tinyasr;

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

bool all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

TinyAsrModelConfig make_tiny_config() {
    TinyAsrModelConfig cfg;
    cfg.num_mel_bins = 16;
    cfg.subsampling_factor = 4;
    cfg.subsampling_channels = 8;
    cfg.encoder_dim = 16;
    cfg.decoder_dim = 16;
    cfg.joiner_dim = 16;
    cfg.context_size = 2;
    cfg.vocab_size = 12;
    cfg.blank_id = 0;
    cfg.frame_shift_ms = 10.0f;

    ZipformerStageConfig s0;
    s0.num_layers = 1;
    s0.downsample_factor = 1;
    s0.d_model = 16;
    s0.num_heads = 4;
    s0.attn_dim = 16;
    s0.value_dim = 16;
    s0.ff_dim = 32;
    s0.conv_kernel = 3;
    s0.pos_head_dim = 4;
    s0.bypass_scale = 0.5f;

    ZipformerStageConfig s1 = s0;
    s1.downsample_factor = 2;
    s1.d_model = 24;
    s1.attn_dim = 24;
    s1.value_dim = 24;
    s1.ff_dim = 48;

    ZipformerStageConfig s2 = s0;
    s2.downsample_factor = 1;

    cfg.stages = {s0, s1, s2};
    return cfg;
}

void test_fp16_bf16_roundtrip() {
    const std::vector<float> vals = {0.0f, -0.0f, 1.0f, -1.5f, 3.25f, 0.0001f, 128.0f, -0.0625f};
    for (float v : vals) {
        const float r16 = f16_to_f32(f32_to_f16(v));
        const float rb16 = bf16_to_f32(f32_to_bf16(v));
        CHECK(std::isfinite(r16));
        CHECK(std::isfinite(rb16));
        CHECK(std::fabs(r16 - v) <= 0.02f * std::max(1.0f, std::fabs(v)));
        CHECK(std::fabs(rb16 - v) <= 0.02f * std::max(1.0f, std::fabs(v)));
    }
    const uint16_t inf16 = f32_to_f16(1e30f);
    CHECK(std::isinf(f16_to_f32(inf16)));
    const uint16_t nan_b16 = f32_to_bf16(std::nanf(""));
    CHECK(std::isnan(bf16_to_f32(nan_b16)));
}

void test_safetensors_roundtrip() {
    const std::vector<float> f32_data = {1.0f, -2.5f, 3.75f, 0.0f, 42.0f, -0.125f};
    std::vector<uint16_t> f16_data(f32_data.size());
    std::vector<uint16_t> bf16_data(f32_data.size());
    for (size_t i = 0; i < f32_data.size(); ++i) {
        f16_data[i] = f32_to_f16(f32_data[i]);
        bf16_data[i] = f32_to_bf16(f32_data[i]);
    }

    std::vector<SafetensorsWriteEntry> entries;
    entries.push_back({"enc.w_f32", TensorDType::F32, {2, 3}, reinterpret_cast<const uint8_t*>(f32_data.data()), f32_data.size() * sizeof(float)});
    entries.push_back({"enc.w_f16", TensorDType::F16, {3, 2}, reinterpret_cast<const uint8_t*>(f16_data.data()), f16_data.size() * sizeof(uint16_t)});
    entries.push_back({"enc.w_bf16", TensorDType::BF16, {6}, reinterpret_cast<const uint8_t*>(bf16_data.data()), bf16_data.size() * sizeof(uint16_t)});

    std::unordered_map<std::string, std::string> meta = {
        {"format", "tinyasr-zipformer2"},
        {"version", "1"},
    };

    std::vector<uint8_t> buf;
    std::string err;
    CHECK(write_safetensors_buffer(entries, meta, buf, err));
    CHECK(err.empty());

    SafetensorsFile st;
    CHECK(st.open_buffer(buf.data(), buf.size(), err));
    CHECK(st.contains("enc.w_f32"));
    CHECK(st.contains("enc.w_f16"));
    CHECK(st.contains("enc.w_bf16"));
    CHECK(st.metadata().size() == 2);
    CHECK(st.metadata().at("format") == "tinyasr-zipformer2");

    std::vector<float> out;
    CHECK(st.to_f32("enc.w_f32", out, err));
    CHECK(out.size() == f32_data.size());
    for (size_t i = 0; i < out.size(); ++i) {
        CHECK(out[i] == f32_data[i]);
    }

    CHECK(st.to_f32("enc.w_f16", out, err));
    CHECK(out.size() == f32_data.size());
    for (size_t i = 0; i < out.size(); ++i) {
        CHECK(std::fabs(out[i] - f32_data[i]) < 1e-2f);
    }

    CHECK(st.to_f32("enc.w_bf16", out, err));
    CHECK(out.size() == f32_data.size());
    for (size_t i = 0; i < out.size(); ++i) {
        CHECK(std::fabs(out[i] - f32_data[i]) < 0.25f);
    }

    // Corrupt header length must fail cleanly
    std::vector<uint8_t> bad = {0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0};
    SafetensorsFile bad_st;
    CHECK(!bad_st.open_buffer(bad.data(), bad.size(), err));
}

void test_int4_pack_dequant() {
    // 4 rows x 35 cols (tests odd inner dim + multi-group with group_size=16)
    const int64_t rows = 4;
    const int64_t cols = 35;
    std::vector<float> src(static_cast<size_t>(rows * cols));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            src[static_cast<size_t>(r * cols + c)] =
                std::sin(static_cast<float>(r * 7 + c * 3) * 0.17f) * 2.0f +
                (r % 2 == 0 ? 0.0f : 0.75f);
        }
    }

    std::string err;
    for (Int4QuantMode mode : {Int4QuantMode::Symmetric, Int4QuantMode::Asymmetric}) {
        Int4Tensor q;
        CHECK(pack_int4(src.data(), {rows, cols}, 16, mode, q, err));
        CHECK(q.packed.size() == static_cast<size_t>(rows * ((cols + 1) / 2)));

        std::vector<float> dq;
        CHECK(dequant_int4(q, dq, err));
        CHECK(dq.size() == src.size());
        CHECK(all_finite(dq));

        float max_err = 0.0f;
        double mse = 0.0;
        for (size_t i = 0; i < src.size(); ++i) {
            const float d = std::fabs(dq[i] - src[i]);
            max_err = std::max(max_err, d);
            mse += static_cast<double>(d) * static_cast<double>(d);
        }
        mse /= static_cast<double>(src.size());
        // 4-bit quantization over [-2, 2.75] has step <= ~0.35; half-step <= ~0.18
        CHECK(max_err < 0.35f);
        CHECK(mse < 0.02);
    }
}

void test_tokenizer_vocab() {
    TokenizerVocab vocab;
    std::string err;
    const std::string content =
        "<blk> 0\n"
        "\xE2\x96\x81hello 1\n"
        "\xE2\x96\x81world 2\n"
        "s 3\n";
    CHECK(vocab.load_tokens_string(content, err));
    CHECK(vocab.size() == 4);
    CHECK(vocab.blank_id() == 0);
    CHECK(vocab.string_to_id("s") == 3);
    CHECK(vocab.id_to_string(0) == "<blk>");
    CHECK(vocab.decode_ids({0, 1, 0, 2, 3, 0}) == "hello worlds");
}

void test_zipformer_forward_finiteness() {
    const auto cfg = make_tiny_config();
    const auto weights = TinyAsrWeights::make_synthetic(cfg, 123);

    const int64_t mel_T = 20; // 4x subsampling -> 5 encoder frames
    std::vector<float> mel(static_cast<size_t>(mel_T * cfg.num_mel_bins));
    for (size_t i = 0; i < mel.size(); ++i) {
        mel[i] = std::cos(static_cast<float>(i) * 0.13f);
    }

    std::vector<float> enc_out;
    int64_t out_T = 0;
    encoder_forward(weights, mel.data(), mel_T, nullptr, enc_out, out_T);
    CHECK(out_T == 5);
    CHECK(enc_out.size() == static_cast<size_t>(out_T * cfg.encoder_dim));
    CHECK(all_finite(enc_out));

    // Check predictor & joiner finiteness
    const int32_t ctx[2] = {0, 3};
    std::vector<float> pred_out;
    predictor_forward(weights.predictor, ctx, pred_out);
    CHECK(pred_out.size() == static_cast<size_t>(cfg.decoder_dim));
    CHECK(all_finite(pred_out));

    std::vector<float> logits;
    joiner_forward(weights.joiner, enc_out.data(), pred_out.data(), logits);
    CHECK(logits.size() == static_cast<size_t>(cfg.vocab_size));
    CHECK(all_finite(logits));
}

void test_greedy_vs_beam_equivalence_peaked() {
    // Construct a trivial transducer where joiner output_linear is identity-like
    // on the first `vocab_size` dims so each encoder frame strongly emits a known token.
    TinyAsrModelConfig cfg;
    cfg.num_mel_bins = 8;
    cfg.encoder_dim = 6;
    cfg.decoder_dim = 6;
    cfg.joiner_dim = 6;
    cfg.context_size = 2;
    cfg.vocab_size = 6;
    cfg.blank_id = 0;
    cfg.frame_shift_ms = 10.0f;
    cfg.subsampling_factor = 4;

    TinyAsrWeights w;
    w.config = cfg;
    w.vocab.set_vocab({
        "<blk>",
        "\xE2\x96\x81""hi",
        "\xE2\x96\x81""there",
        "!",
        "a",
        "b",
    }, 0);

    // Zero predictor embedding & weights -> dec_proj is always 0
    w.predictor.vocab_size = cfg.vocab_size;
    w.predictor.decoder_dim = cfg.decoder_dim;
    w.predictor.context_size = cfg.context_size;
    w.predictor.embedding.assign(static_cast<size_t>(cfg.vocab_size * cfg.decoder_dim), 0.0f);
    w.predictor.conv.in_ch = cfg.decoder_dim;
    w.predictor.conv.out_ch = cfg.decoder_dim;
    w.predictor.conv.kernel = cfg.context_size;
    w.predictor.conv.groups = cfg.decoder_dim;
    w.predictor.conv.weight.assign(static_cast<size_t>(cfg.decoder_dim * cfg.context_size), 0.0f);

    w.joiner.encoder_proj.in_dim = cfg.encoder_dim;
    w.joiner.encoder_proj.out_dim = cfg.joiner_dim;
    w.joiner.encoder_proj.weight.assign(static_cast<size_t>(cfg.joiner_dim * cfg.encoder_dim), 0.0f);
    w.joiner.decoder_proj.in_dim = cfg.decoder_dim;
    w.joiner.decoder_proj.out_dim = cfg.joiner_dim;
    w.joiner.decoder_proj.weight.assign(static_cast<size_t>(cfg.joiner_dim * cfg.decoder_dim), 0.0f);

    w.joiner.output_linear.in_dim = cfg.joiner_dim;
    w.joiner.output_linear.out_dim = cfg.vocab_size;
    w.joiner.output_linear.weight.assign(static_cast<size_t>(cfg.vocab_size * cfg.joiner_dim), 0.0f);
    for (int32_t i = 0; i < cfg.vocab_size; ++i) {
        w.joiner.output_linear.weight[static_cast<size_t>(i * cfg.joiner_dim + i)] = 10.0f;
    }

    // Target sequence across 5 frames: [blank, 1, blank, 2, 3]
    const std::vector<int32_t> frame_targets = {0, 1, 0, 2, 3};
    std::vector<float> enc_proj(frame_targets.size() * static_cast<size_t>(cfg.joiner_dim), -1.0f);
    for (size_t t = 0; t < frame_targets.size(); ++t) {
        enc_proj[t * static_cast<size_t>(cfg.joiner_dim) + static_cast<size_t>(frame_targets[t])] = 1.0f;
    }

    const TranscriptSegment greedy = greedy_decode_projected(w, enc_proj.data(), static_cast<int64_t>(frame_targets.size()), 1, 0.0f);
    BeamSearchConfig bcfg;
    bcfg.beam_size = 4;
    bcfg.max_sym_per_frame = 1;
    const TranscriptSegment beam = modified_beam_search_projected(w, enc_proj.data(), static_cast<int64_t>(frame_targets.size()), bcfg);

    const std::vector<int32_t> expected = {1, 2, 3};
    CHECK(greedy.tokens == expected);
    CHECK(beam.tokens == expected);
    CHECK(greedy.text == "hi there!");
    CHECK(beam.text == "hi there!");
    CHECK(beam.word_timestamps.size() == 2);
    if (beam.word_timestamps.size() == 2) {
        CHECK(beam.word_timestamps[0].word == "hi");
        CHECK(beam.word_timestamps[0].start_ms == 40);
        CHECK(beam.word_timestamps[1].word == "there!");
        CHECK(beam.word_timestamps[1].start_ms == 120);
        CHECK(beam.word_timestamps[1].end_ms == 200);
    }
}

void test_streaming_chunk_state_continuity() {
    const auto cfg = make_tiny_config();
    const auto weights = TinyAsrWeights::make_synthetic(cfg, 777);

    const int64_t chunk_T = 16; // 4 encoder frames per chunk
    std::vector<float> chunk1(static_cast<size_t>(chunk_T * cfg.num_mel_bins));
    std::vector<float> chunk2(static_cast<size_t>(chunk_T * cfg.num_mel_bins));
    for (size_t i = 0; i < chunk1.size(); ++i) {
        chunk1[i] = std::sin(static_cast<float>(i) * 0.11f);
        chunk2[i] = std::sin(static_cast<float>(i + chunk1.size()) * 0.11f);
    }

    GreedyStreamState state;
    state.init(cfg, 6); // bounded left context of 6 frames

    const auto seg1 = greedy_decode_chunk(weights, chunk1.data(), chunk_T, state);
    CHECK(state.encoder.total_input_frames == chunk_T);
    CHECK(state.encoder.total_encoder_frames == 4);
    CHECK(state.frames_decoded == 4);
    CHECK(seg1.start_ms == 0);
    CHECK(seg1.end_ms == 160);
    CHECK(state.predictor.valid);
    CHECK(state.encoder.stages[0].layers[0].processed_frames == 4);
    CHECK(all_finite(state.encoder.stages[0].layers[0].conv_state));
    CHECK(all_finite(state.encoder.stages[0].layers[0].attn_k));

    const auto seg2 = greedy_decode_chunk(weights, chunk2.data(), chunk_T, state);
    CHECK(state.encoder.total_input_frames == 2 * chunk_T);
    CHECK(state.encoder.total_encoder_frames == 8);
    CHECK(state.frames_decoded == 8);
    CHECK(seg2.start_ms == 160);
    CHECK(seg2.end_ms == 320);
    // KV left-context cache must stay bounded by max_left_context=6
    const int64_t cached_s0 = static_cast<int64_t>(state.encoder.stages[0].layers[0].attn_k.size()) / cfg.stages[0].attn_dim;
    CHECK(cached_s0 == 6);
    CHECK(state.encoder.stages[0].layers[0].processed_frames == 8);

    // Determinism check after reset
    const std::vector<int32_t> first_tokens = seg1.tokens;
    const std::vector<int32_t> second_tokens = seg2.tokens;
    state.reset(cfg);
    CHECK(state.frames_decoded == 0);
    CHECK(state.encoder.total_encoder_frames == 0);
    const auto seg1_b = greedy_decode_chunk(weights, chunk1.data(), chunk_T, state);
    const auto seg2_b = greedy_decode_chunk(weights, chunk2.data(), chunk_T, state);
    CHECK(seg1_b.tokens == first_tokens);
    CHECK(seg2_b.tokens == second_tokens);
}

} // namespace

int main() {
    test_fp16_bf16_roundtrip();
    test_safetensors_roundtrip();
    test_int4_pack_dequant();
    test_tokenizer_vocab();
    test_zipformer_forward_finiteness();
    test_greedy_vs_beam_equivalence_peaked();
    test_streaming_chunk_state_continuity();

    if (g_failures == 0) {
        std::cout << "ALL tinyasr_core_tests PASSED (7/7)\n";
        return 0;
    }
    std::cerr << "tinyasr_core_tests FAILED with " << g_failures << " assertion(s)\n";
    return 1;
}
