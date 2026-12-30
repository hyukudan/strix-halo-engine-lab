#include "strix/tinyasr/loader.hpp"
#include "strix/tinyasr/transducer.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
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
    cfg.num_mel_bins = 24;
    cfg.subsampling_factor = 4; // 2 in embed * 2 in downsample_output
    cfg.subsampling_channels = 8;
    cfg.encoder_dim = 24;
    cfg.decoder_dim = 16;
    cfg.joiner_dim = 16;
    cfg.context_size = 2;
    cfg.vocab_size = 12;
    cfg.shared_vocab_size = 4;
    cfg.lang_vocab_size = 4;
    cfg.num_langs = 2;
    cfg.num_lang_embeds = 4;
    cfg.blank_id = 0;
    cfg.eou_id = -1;
    cfg.pos_dim = 8;
    cfg.output_downsample_factor = 2;
    cfg.frame_shift_ms = 10.0f;
    cfg.norm_eps = 0.0f;

    ZipformerStageConfig s0;
    s0.num_layers = 1;
    s0.downsample_factor = 1;
    s0.d_model = 16;
    s0.num_heads = 4;
    s0.query_head_dim = 4;
    s0.value_head_dim = 4;
    s0.pos_head_dim = 2;
    s0.attn_dim = 16;
    s0.value_dim = 16;
    s0.ff_dim = 32;
    s0.conv_kernel = 5;
    s0.bypass_scale = 0.5f;

    ZipformerStageConfig s1 = s0;
    s1.downsample_factor = 2;
    s1.d_model = 24;
    s1.attn_dim = 16;
    s1.value_dim = 16;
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

void test_safetensors_roundtrip_and_scalar() {
    const std::vector<float> f32_data = {1.0f, -2.5f, 3.75f, 0.0f, 42.0f, -0.125f};
    const float scalar_val = 0.75f;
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
    entries.push_back({"enc.scalar", TensorDType::F32, {}, reinterpret_cast<const uint8_t*>(&scalar_val), sizeof(float)});

    std::unordered_map<std::string, std::string> meta = {
        {"format", "tinyasr-zipformer-v9a"},
        {"version", "1"},
    };

    std::vector<uint8_t> buf;
    std::string err;
    CHECK(write_safetensors_buffer(entries, meta, buf, err));
    CHECK(err.empty());

    SafetensorsFile st;
    CHECK(st.open_buffer(buf.data(), buf.size(), err));
    CHECK(st.contains("enc.scalar"));
    const TensorView* sc = st.find("enc.scalar");
    CHECK(sc != nullptr && sc->numel() == 1); // P0 #4 scalar fix

    std::vector<float> out;
    CHECK(st.to_f32("enc.scalar", out, err));
    CHECK(out.size() == 1 && out[0] == scalar_val);

    CHECK(st.to_f32("enc.w_f32", out, err));
    CHECK(out == f32_data);

    CHECK(st.to_f32("enc.w_f16", out, err));
    for (size_t i = 0; i < out.size(); ++i) {
        CHECK(std::fabs(out[i] - f32_data[i]) < 1e-2f);
    }

    CHECK(st.to_f32("enc.w_bf16", out, err));
    for (size_t i = 0; i < out.size(); ++i) {
        CHECK(std::fabs(out[i] - f32_data[i]) < 0.25f);
    }

    std::vector<uint8_t> bad = {0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0};
    SafetensorsFile bad_st;
    CHECK(!bad_st.open_buffer(bad.data(), bad.size(), err));
}

void test_int4_symmetric_pack_dequant() {
    // 4 rows x 70 cols (group_size = 64, matching TZF symmetric INT4)
    const int64_t rows = 4;
    const int64_t cols = 70;
    std::vector<float> src(static_cast<size_t>(rows * cols));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            src[static_cast<size_t>(r * cols + c)] =
                std::sin(static_cast<float>(r * 7 + c * 3) * 0.17f) * 2.0f;
        }
    }

    std::string err;
    Int4Tensor q;
    CHECK(pack_int4(src.data(), {rows, cols}, 64, q, err));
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
    CHECK(max_err < 0.35f);
    CHECK(mse < 0.02);
}

void test_tokenizer_vocab_txt_and_json() {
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

    // JSON array test with <eou> override at id 12 and per-language duplicate keying
    std::string js = "[";
    for (int i = 0; i < 40; ++i) {
        if (i > 0) js += ",";
        if (i == 0) js += "\"<blk>\"";
        else if (i == 1) js += "\"<sos/eos>\"";
        else if (i == 2) js += "\"<unk>\"";
        else if (i == 12) js += "\"\\\"\""; // id 12 prints '"' in tokens.json
        else if (i == 32) js += "\"\\u2581cat\"";
        else if (i == 36) js += "\"\\u2581cat\""; // duplicate in lang 1
        else js += "\"p" + std::to_string(i) + "\"";
    }
    js += "]";

    TokenizerVocab jv;
    CHECK(jv.load_tokens_json_string(js, err, 32, 4, {"en", "es"}, 12));
    CHECK(jv.size() == 40);
    CHECK(jv.id_to_string(12) == "<eou>");
    CHECK(jv.is_special_token(12));
    CHECK(jv.string_to_id("\xE2\x96\x81""cat", 0) == 32);
    CHECK(jv.string_to_id("\xE2\x96\x81""cat", 1) == 36);
    CHECK(jv.decode_ids({0, 12, 32, 12}) == "cat");
}

void test_zipformer_v9a_forward_finiteness_and_predictor_groups() {
    const auto cfg = make_tiny_config();
    const auto weights = TinyAsrWeights::make_synthetic(cfg, 123);

    // 23 mel frames -> embed T' = (23 - 7) / 2 = 8 -> downsample /2 -> 4 encoder frames
    const int64_t mel_T = 23;
    std::vector<float> mel(static_cast<size_t>(mel_T * cfg.num_mel_bins));
    for (size_t i = 0; i < mel.size(); ++i) {
        mel[i] = std::cos(static_cast<float>(i) * 0.13f);
    }

    std::vector<float> enc_out;
    int64_t out_T = 0;
    encoder_forward(weights, mel.data(), mel_T, nullptr, enc_out, out_T, 0);
    CHECK(out_T == 4);
    CHECK(enc_out.size() == static_cast<size_t>(out_T * cfg.encoder_dim));
    CHECK(all_finite(enc_out));

    // Predictor grouped conv + negative ID -> zero embedding
    CHECK(weights.predictor.conv.groups == cfg.decoder_dim / 4);
    const int32_t ctx_neg[2] = {-1, -1};
    std::vector<float> pred_neg;
    predictor_forward(weights.predictor, ctx_neg, pred_neg);
    CHECK(pred_neg.size() == static_cast<size_t>(cfg.decoder_dim));
    for (float v : pred_neg) CHECK(v == 0.0f);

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
    TinyAsrModelConfig cfg;
    cfg.num_mel_bins = 8;
    cfg.encoder_dim = 6;
    cfg.decoder_dim = 4;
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
    }, 0, -1);

    w.predictor.vocab_size = cfg.vocab_size;
    w.predictor.decoder_dim = cfg.decoder_dim;
    w.predictor.context_size = cfg.context_size;
    w.predictor.embedding.assign(static_cast<size_t>(cfg.vocab_size * cfg.decoder_dim), 0.0f);
    w.predictor.conv.in_ch = cfg.decoder_dim;
    w.predictor.conv.out_ch = cfg.decoder_dim;
    w.predictor.conv.kernel = cfg.context_size;
    w.predictor.conv.groups = 1; // 1 group of 4
    w.predictor.conv.weight.assign(static_cast<size_t>(cfg.decoder_dim * 4 * cfg.context_size), 0.0f);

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

    const std::vector<int32_t> frame_targets = {0, 1, 0, 2, 3};
    std::vector<float> enc_proj(frame_targets.size() * static_cast<size_t>(cfg.joiner_dim), -1.0f);
    for (size_t t = 0; t < frame_targets.size(); ++t) {
        enc_proj[t * static_cast<size_t>(cfg.joiner_dim) + static_cast<size_t>(frame_targets[t])] = 1.0f;
    }

    const TranscriptSegment greedy = greedy_decode_projected(w, enc_proj.data(), static_cast<int64_t>(frame_targets.size()), 1, 0.0f, -1);
    BeamSearchConfig bcfg;
    bcfg.beam_size = 4;
    bcfg.max_sym_per_frame = 1;
    bcfg.lang_idx = -1;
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

void test_real_v9a_checkpoint_load_and_forward() {
    const std::string st_path = "D:/models/TinyASR/weights/checkpoints_float32_en-es-it-pt_model.safetensors";
    const std::string cfg_path = "D:/models/TinyASR/weights/checkpoints_float32_en-es-it-pt_config.json";
    const std::string tok_path = "D:/models/TinyASR/weights/checkpoints_float32_en-es-it-pt_tokens.json";

    if (!std::filesystem::exists(st_path) ||
        !std::filesystem::exists(cfg_path) ||
        !std::filesystem::exists(tok_path)) {
        std::cout << "[SKIP] real v9a checkpoint not present on disk\n";
        return;
    }

    std::string err;
    TinyAsrModelConfig cfg;
    CHECK(cfg.load_config_json(cfg_path, err));
    CHECK(err.empty());
    CHECK(cfg.architecture == "zipformer");
    CHECK(cfg.vocab_size == 4128);
    CHECK(cfg.stages.size() == 6);
    CHECK(cfg.stages[3].num_layers == 3);
    CHECK(cfg.pos_dim == 48);
    CHECK(cfg.lang_codes.size() == 4);

    SafetensorsFile st;
    CHECK(st.open_file(st_path, err));
    CHECK(st.tensors().size() == 790);

    TinyAsrWeights weights;
    const bool loaded = weights.load_from_safetensors(st, cfg, err);
    if (!loaded) {
        std::cerr << "[FAIL] load_from_safetensors error: " << err << "\n";
    }
    CHECK(loaded);
    CHECK(weights.loaded_tensor_count + weights.skipped_allowlist_count == 790);
    CHECK(weights.skipped_allowlist_count == 19); // 4 simple_* + 15 dead layers.L.bypass_scale
    CHECK(weights.predictor.conv.groups == 128);
    std::cout << "[PASS] real v9a checkpoint loaded: "
              << weights.loaded_tensor_count << " live tensors + "
              << weights.skipped_allowlist_count << " allowlisted = "
              << (weights.loaded_tensor_count + weights.skipped_allowlist_count) << " total\n";

    CHECK(weights.vocab.load_tokens_json(
        tok_path, err, cfg.shared_vocab_size, cfg.lang_vocab_size, cfg.lang_codes, cfg.eou_id));
    CHECK(weights.vocab.size() == 4128);
    CHECK(weights.vocab.id_to_string(12) == "<eou>");
    CHECK(weights.vocab.is_special_token(12));
    CHECK(weights.vocab.allowed_token_ids_for_lang(0).size() == 1056); // shared + en
    CHECK(weights.vocab.allowed_token_ids_for_lang(1).size() == 2080); // shared + en + es

    // Run 1 real forward pass: 23 mel frames -> embed (23-7)//2 = 8 -> /2 = 4 frames @ 25 Hz
    const int64_t mel_T = 23;
    std::vector<float> mel(static_cast<size_t>(mel_T * cfg.num_mel_bins), 0.0f);
    for (size_t i = 0; i < mel.size(); ++i) {
        mel[i] = std::sin(static_cast<float>(i) * 0.05f) * 0.5f;
    }

    std::vector<float> enc_out;
    int64_t out_T = 0;
    encoder_forward(weights, mel.data(), mel_T, nullptr, enc_out, out_T, /*es=*/1);
    CHECK(out_T == 4);
    CHECK(enc_out.size() == static_cast<size_t>(out_T * 512));
    CHECK(all_finite(enc_out));
    std::cout << "[PASS] real v9a forward pass: mel[" << mel_T << ", 80] -> enc["
              << out_T << ", 512] (25 Hz, finite=true)\n";
}

void test_start_context_and_bad_int4_shape() {
    // M1: PredictorCache::reset fills first (context_size - 1) entries with -1, last with blank_id.
    PredictorCache pc;
    pc.reset(2, 0);
    CHECK(pc.context.size() == 2);
    CHECK(pc.context[0] == -1);
    CHECK(pc.context[1] == 0);
    pc.reset(1, 5);
    CHECK(pc.context.size() == 1 && pc.context[0] == 5);
    pc.reset(3, 7);
    CHECK(pc.context == (std::vector<int32_t>{-1, -1, 7}));

    // 4.1: Malformed INT4 safetensors shape / scales must be rejected cleanly by load_from_safetensors.
    TinyAsrModelConfig cfg = make_tiny_config();
    const int32_t c1 = 8;
    const int32_t c2 = 32;
    const int32_t c3 = 128;
    std::vector<std::vector<float>> dummy_f32;
    std::vector<SafetensorsWriteEntry> entries;
    auto push_f32 = [&](const std::string& name, const std::vector<int64_t>& shape) {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        dummy_f32.emplace_back(n, 0.0f);
        entries.push_back({name, TensorDType::F32, shape,
                           reinterpret_cast<const uint8_t*>(dummy_f32.back().data()),
                           dummy_f32.back().size() * sizeof(float)});
    };
    push_f32("encoder_embed.conv.0.weight", {c1, 1, 3, 3});
    push_f32("encoder_embed.conv.0.bias", {c1});
    push_f32("encoder_embed.conv.4.weight", {c2, c1, 3, 3});
    push_f32("encoder_embed.conv.4.bias", {c2});
    push_f32("encoder_embed.conv.7.weight", {c3, c2, 3, 3});
    push_f32("encoder_embed.conv.7.bias", {c3});
    push_f32("encoder_embed.convnext.depthwise_conv.weight", {c3, 1, 7, 7});
    push_f32("encoder_embed.convnext.depthwise_conv.bias", {c3});
    push_f32("encoder_embed.convnext.pointwise_conv1.weight", {c3 * 3, c3, 1, 1});
    push_f32("encoder_embed.convnext.pointwise_conv1.bias", {c3 * 3});
    push_f32("encoder_embed.convnext.pointwise_conv2.weight", {c3, c3 * 3, 1, 1});
    push_f32("encoder_embed.convnext.pointwise_conv2.bias", {c3});

    std::vector<uint8_t> bad_w(16, 0x88);   // 4x4 bytes (far smaller than expected)
    std::vector<float> bad_s(2, 0.5f);      // fewer scales than rows (would yield gpr == 0)
    entries.push_back({"encoder_embed.out.weight", TensorDType::U8, {4, 4}, bad_w.data(), bad_w.size()});
    entries.push_back({"encoder_embed.out.weight.scales", TensorDType::F32, {2},
                       reinterpret_cast<const uint8_t*>(bad_s.data()), bad_s.size() * sizeof(float)});
    std::vector<uint8_t> buf;
    std::string err;
    CHECK(write_safetensors_buffer(entries, {}, buf, err));

    SafetensorsFile st;
    CHECK(st.open_buffer(buf.data(), buf.size(), err));
    TinyAsrWeights weights;
    CHECK(!weights.load_from_safetensors(st, cfg, err));
    CHECK(err.find("INT4") != std::string::npos);
    std::cout << "[PASS] test_start_context_and_bad_int4_shape (err=\"" << err << "\")\n";
}

} // namespace

int main() {
    test_fp16_bf16_roundtrip();
    test_safetensors_roundtrip_and_scalar();
    test_int4_symmetric_pack_dequant();
    test_tokenizer_vocab_txt_and_json();
    test_zipformer_v9a_forward_finiteness_and_predictor_groups();
    test_greedy_vs_beam_equivalence_peaked();
    test_start_context_and_bad_int4_shape();
    test_real_v9a_checkpoint_load_and_forward();

    if (g_failures == 0) {
        std::cout << "ALL tinyasr_core_tests PASSED (8/8)\n";
        return 0;
    }
    std::cerr << "tinyasr_core_tests FAILED with " << g_failures << " assertion(s)\n";
    return 1;
}
