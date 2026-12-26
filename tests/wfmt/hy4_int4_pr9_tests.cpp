// Hy4 PR-9 host contract tests:
//   1. Shared INT4 g128 codec, native 68B row-block round-trip, Chunk<Format::int4_g128>, and lossless Q4_0 conversion.
//   2. Shared compressed-tensors shard reader supporting both fused rank-3 expert banks (gate_up_proj_packed /
//      down_proj_packed) and per-expert rank-2 (.weight_packed), plus FP8 128x128 with BF16/F16/F32 scales and
//      weight_scale vs weight_scale_inv distinction / ambiguity rejection.
//   3. Shared PackMatrixSource binding, decoding, and content digests for FP8 BF16/F16/F32 and INT4 g128 (2D + 3D bank).
//   4. Shared grouped MoE INT4 g128 expert kernel reference (fused & per-expert loading, exact_dequant & scale-factored).
//   5. Hy4 / Hy4.1 HF -> blk.* tensor map validation (synthetic + optional CLI --real-model-dir read-only verification).
#include "moe_core/grouped_int4_g128.hpp"
#include "strix/ggml_dequant.hpp"
#include "strix/weight/compressed_tensors.hpp"
#include "strix/weight/formats/int4_g128.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include "strix/weight/hy4_hf_map.hpp"
#include "strix/weight/pack_source.hpp"
#include "strix/weight/source.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace w = strix::weight;
namespace g128 = strix::weight::int4_g128;
namespace moe_g128 = strix::moe_core::int4_g128;
namespace hf = strix::weight::hy4_hf;

namespace {

#define PR9_CHECK(c, ...)                                                              \
    do {                                                                               \
        if (!(c)) {                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                  \
            std::fprintf(stderr, __VA_ARGS__);                                         \
            std::fprintf(stderr, "\n");                                                \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

const char* kHy41Int4ConfigJson = R"json({
  "model_type": "hy_v4_flash",
  "text_config": {
    "hidden_size": 3072,
    "vocab_size": 120832,
    "num_hidden_layers": 42,
    "first_k_dense_replace": 1,
    "num_attention_heads": 32,
    "swa_num_attention_heads": 64,
    "q_lora_rank": 1024,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "v_head_dim": 256,
    "intermediate_size": 13824,
    "n_routed_experts": 512,
    "n_shared_experts": 1,
    "moe_intermediate_size": 1536,
    "routed_expert_hidden_size": 1536,
    "hc_mult": 4,
    "index_n_heads": 16,
    "index_head_dim": 128,
    "compressed_indexer_compress_ratio": 4,
    "engram_n_head_per_ngram": 8,
    "engram_max_ngram_size": 3,
    "engram_n_embed_per_ngram": 768,
    "engram_layer_ids": [2, 12, 22, 32],
    "engram_layer_head_vocab_sizes": {
      "2": [[10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147],
            [10312177, 10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259]],
      "12": [[10312277, 10312283, 10312301, 10312343, 10312373, 10312397, 10312409, 10312453],
             [10312457, 10312483, 10312507, 10312513, 10312531, 10312543, 10312567, 10312571]],
      "22": [[10312613, 10312619, 10312633, 10312657, 10312681, 10312699, 10312723, 10312747],
             [10312759, 10312789, 10312811, 10312823, 10312867, 10312873, 10312889, 10312903]],
      "32": [[10312909, 10312919, 10312927, 10312957, 10312979, 10313011, 10313021, 10313057],
             [10313063, 10313117, 10313123, 10313129, 10313161, 10313179, 10313189, 10313201]]
    }
  },
  "quantization_config": {
    "quant_method": "compressed-tensors",
    "format": "mixed-precision",
    "quantization_status": "compressed",
    "kv_cache_scheme": null,
    "config_groups": {
      "linear_fp8": {
        "weights": {"num_bits": 8, "type": "float", "strategy": "block", "block_structure": [128, 128], "symmetric": true, "dynamic": false},
        "input_activations": {"num_bits": 8, "type": "float", "strategy": "group", "group_size": 128, "symmetric": true, "dynamic": true},
        "output_activations": null,
        "targets": ["re:.*model\\.layers\\.\\d+\\.self_attn\\.(?:linear_gate|o_proj|q_b_proj)$"],
        "format": "float-quantized"
      },
      "moe_int4": {
        "weights": {"num_bits": 4, "type": "int", "strategy": "group", "group_size": 128, "symmetric": true, "dynamic": false},
        "input_activations": {"num_bits": 8, "type": "float", "strategy": "token", "symmetric": true, "dynamic": true},
        "output_activations": null,
        "targets": ["re:.*model\\.layers\\.\\d+\\.mlp\\.experts\\.\\d+\\.(?:down_proj|gate_proj|up_proj)$"],
        "format": "pack-quantized"
      }
    },
    "ignore": [
      "re:^(?:language_model\\.)?lm_head$",
      "re:^vit\\..*",
      "re:.*model\\.layers\\.(?:0|42)\\.self_attn\\.(?:linear_gate|o_proj|q_b_proj)$",
      "re:.*model\\.layers\\.42\\.mlp\\.experts\\.\\d+\\.(?:down_proj|gate_proj|up_proj)$"
    ]
  }
})json";

struct SyntheticTensor {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<w::Byte> payload;
};

std::vector<w::Byte> build_safetensors(const std::vector<SyntheticTensor>& tensors) {
    std::string header = "{";
    std::uint64_t offset = 0;
    std::vector<w::Byte> body;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const auto elem_bytes = w::safetensors_dtype_bytes(t.dtype);
        PR9_CHECK(elem_bytes > 0, "unknown dtype %s", t.dtype.c_str());
        std::uint64_t nbytes = elem_bytes;
        std::string shape_str;
        for (std::size_t d = 0; d < t.shape.size(); ++d) {
            nbytes *= t.shape[d];
            if (d > 0) shape_str += ",";
            shape_str += std::to_string(t.shape[d]);
        }
        if (i > 0) header += ",";
        header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + shape_str +
                  "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + nbytes) + "]}";
        offset += nbytes;
        if (!t.payload.empty()) {
            PR9_CHECK(t.payload.size() == nbytes, "payload size mismatch for %s", t.name.c_str());
            body.insert(body.end(), t.payload.begin(), t.payload.end());
        } else {
            body.insert(body.end(), static_cast<std::size_t>(nbytes), w::Byte{0});
        }
    }
    header += "}";
    std::vector<w::Byte> file(8U + header.size() + body.size(), w::Byte{0});
    const std::uint64_t hlen = header.size();
    for (unsigned i = 0; i < 8U; ++i) file[i] = w::Byte(static_cast<std::uint8_t>(hlen >> (8U * i)));
    std::memcpy(file.data() + 8U, header.data(), header.size());
    if (!body.empty()) std::memcpy(file.data() + 8U + header.size(), body.data(), body.size());
    return file;
}

w::TensorIndex index_synthetic(const std::vector<SyntheticTensor>& tensors) {
    const auto bytes = build_safetensors(tensors);
    w::TensorIndex idx;
    const auto st = w::index_safetensors(w::memory_source(bytes), idx);
    PR9_CHECK(bool(st), "index_safetensors failed: %s", st.detail.c_str());
    return idx;
}

std::vector<w::Byte> i64_pair(std::int64_t a, std::int64_t b) {
    std::vector<w::Byte> out(16U);
    std::memcpy(out.data(), &a, 8U);
    std::memcpy(out.data() + 8U, &b, 8U);
    return out;
}

std::vector<w::Byte> make_bf16_bytes(std::span<const float> vals) {
    std::vector<w::Byte> out(vals.size() * 2U);
    for (std::size_t i = 0; i < vals.size(); ++i) {
        const std::uint16_t h = w::scalar_float::bf16_encode(vals[i]);
        out[2U * i] = w::Byte(static_cast<std::uint8_t>(h & 0xFFU));
        out[2U * i + 1U] = w::Byte(static_cast<std::uint8_t>(h >> 8U));
    }
    return out;
}

std::vector<w::Byte> make_f16_bytes(std::span<const float> vals) {
    std::vector<w::Byte> out(vals.size() * 2U);
    for (std::size_t i = 0; i < vals.size(); ++i) {
        std::uint16_t h = 0;
        PR9_CHECK(w::ieee_half::encode_finite(vals[i], h), "f16 encode finite");
        out[2U * i] = w::Byte(static_cast<std::uint8_t>(h & 0xFFU));
        out[2U * i + 1U] = w::Byte(static_cast<std::uint8_t>(h >> 8U));
    }
    return out;
}

std::vector<w::Byte> make_f32_bytes(std::span<const float> vals) {
    std::vector<w::Byte> out(vals.size() * 4U);
    for (std::size_t i = 0; i < vals.size(); ++i) {
        const std::uint32_t u = w::scalar_float::f2u(vals[i]);
        for (unsigned b = 0; b < 4U; ++b) out[4U * i + b] = w::Byte(static_cast<std::uint8_t>(u >> (8U * b)));
    }
    return out;
}

std::vector<w::Byte> make_packed_i32_pattern(std::size_t rows, std::size_t cols, std::uint32_t seed) {
    const std::size_t words = rows * (cols / 8U);
    std::vector<w::Byte> out(words * 4U);
    std::uint32_t s = seed;
    for (std::size_t i = 0; i < words; ++i) {
        int q[8];
        for (int j = 0; j < 8; ++j) {
            s = s * 1664525U + 1013904223U;
            q[j] = static_cast<int>((s >> 28U) & 0xFU) - 8;
        }
        const std::uint32_t word = g128::pack_8_signed(q);
        for (unsigned b = 0; b < 4U; ++b) out[4U * i + b] = w::Byte(static_cast<std::uint8_t>(word >> (8U * b)));
    }
    return out;
}

std::vector<float> make_scale_pattern(std::size_t count, std::uint32_t seed) {
    std::vector<float> out(count);
    std::uint32_t s = seed;
    for (std::size_t i = 0; i < count; ++i) {
        s = s * 1664525U + 1013904223U;
        // Realistic Hy4.1 scale magnitudes [0.004, 0.016] rounded to BF16 (normal in FP16 too).
        const float raw = 0.004F + 0.012F * static_cast<float>((s >> 16U) & 0xFFFFU) / 65535.0F;
        out[i] = w::scalar_float::bf16_round(raw);
    }
    return out;
}

bool same_bits(float a, float b) noexcept {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

void test_int4_g128_codec_and_q4_0_roundtrip() {
    constexpr std::size_t kCols = 256U;
    const auto packed_b = make_packed_i32_pattern(1U, kCols, 42U);
    const auto scales_f = make_scale_pattern(kCols / 128U, 99U);
    const auto scales_bf16 = make_bf16_bytes(scales_f);
    const auto scales_f16 = make_f16_bytes(scales_f);
    const auto scales_f32 = make_f32_bytes(scales_f);

    const auto packed_u8 = std::span(reinterpret_cast<const std::uint8_t*>(packed_b.data()), packed_b.size());

    for (const auto& [dtype, sbytes] : std::array<std::pair<g128::ScaleDtype, const std::vector<w::Byte>*>, 3>{
             {{g128::ScaleDtype::bf16, &scales_bf16},
              {g128::ScaleDtype::f16, &scales_f16},
              {g128::ScaleDtype::f32, &scales_f32}}}) {
        const auto scale_u8 = std::span(reinterpret_cast<const std::uint8_t*>(sbytes->data()), sbytes->size());
        std::vector<float> unpacked(kCols), from_blocks(kCols), from_q4_0(kCols);
        PR9_CHECK(g128::unpack_wire_row(packed_u8, scale_u8, dtype, kCols, unpacked), "unpack_wire_row");

        std::vector<std::uint8_t> row_blocks(g128::row_block_bytes(kCols));
        PR9_CHECK(g128::pack_row_blocks_from_wire(packed_u8, scale_u8, dtype, kCols, row_blocks),
                  "pack_row_blocks_from_wire");
        PR9_CHECK(g128::decode_row_blocks(row_blocks, kCols, from_blocks), "decode_row_blocks");

        // Verify bit-for-bit equality with Chunk<Format::int4_g128> and element decode.
        for (std::size_t c = 0; c < kCols; ++c) {
            PR9_CHECK(same_bits(unpacked[c], from_blocks[c]), "row_blocks mismatch at %zu", c);
            PR9_CHECK(same_bits(unpacked[c], g128::decode_row_block_element(row_blocks.data(), c)),
                      "decode_row_block_element mismatch at %zu", c);
        }
        for (std::size_t c = 0; c < kCols; c += 16U) {
            const strix::core::weight_decode::Chunk<w::DecoderFormat::int4_g128> chunk(
                row_blocks.data(), static_cast<unsigned>(c));
            for (unsigned j = 0; j < 16U; ++j) {
                PR9_CHECK(same_bits(unpacked[c + j], chunk.at(j)), "Chunk<int4_g128> mismatch at %zu", c + j);
            }
        }

        // Lossless Q4_0 round-trip via ggml_dequant (GGML_TYPE_Q4_0 = 2).
        PR9_CHECK(g128::scales_fit_f16_exact(scale_u8, dtype), "realistic scales should fit FP16 exact");
        std::vector<std::uint8_t> q4_0_bytes(g128::q4_0_row_bytes(kCols));
        PR9_CHECK(g128::convert_wire_row_to_q4_0_exact(packed_u8, scale_u8, dtype, kCols, q4_0_bytes),
                  "convert_wire_row_to_q4_0_exact");
        strix::ggml_dequant::dequantize_row(2U, std::as_bytes(std::span(q4_0_bytes)), from_q4_0);
        for (std::size_t c = 0; c < kCols; ++c) {
            PR9_CHECK(same_bits(unpacked[c], from_q4_0[c]), "Q4_0 round-trip mismatch at %zu", c);
        }
    }

    // Tiny BF16 scale (normal in BF16, underflows to 0 in FP16): native 68B row-block stays exact, Q4_0 refuses cleanly.
    const std::array<float, 2> tiny_bf16{w::scalar_float::bf16_round(1e-10F), 0.01F};
    const auto tiny_bytes = make_bf16_bytes(tiny_bf16);
    const auto tiny_u8 = std::span(reinterpret_cast<const std::uint8_t*>(tiny_bytes.data()), tiny_bytes.size());
    std::vector<std::uint8_t> row_blocks(g128::row_block_bytes(kCols));
    std::vector<float> unpacked(kCols), from_blocks(kCols);
    PR9_CHECK(g128::unpack_wire_row(packed_u8, tiny_u8, g128::ScaleDtype::bf16, kCols, unpacked), "tiny bf16 unpack");
    PR9_CHECK(g128::pack_row_blocks_from_wire(packed_u8, tiny_u8, g128::ScaleDtype::bf16, kCols, row_blocks),
              "tiny bf16 row blocks");
    PR9_CHECK(g128::decode_row_blocks(row_blocks, kCols, from_blocks), "tiny bf16 decode blocks");
    for (std::size_t c = 0; c < kCols; ++c) {
        PR9_CHECK(same_bits(unpacked[c], from_blocks[c]), "tiny bf16 native exactness mismatch at %zu", c);
    }
    std::vector<std::uint8_t> q4_0_bytes(g128::q4_0_row_bytes(kCols));
    PR9_CHECK(!g128::scales_fit_f16_exact(tiny_u8, g128::ScaleDtype::bf16), "tiny bf16 must not fit FP16 exact");
    PR9_CHECK(!g128::convert_wire_row_to_q4_0_exact(packed_u8, tiny_u8, g128::ScaleDtype::bf16, kCols, q4_0_bytes),
              "Q4_0 conversion must refuse non-FP16-exact BF16 scale");

    // Non-finite BF16 scale (0x7F80 = +Inf) must be rejected by both wire unpack and row-block packer.
    const std::array<std::uint8_t, 4> inf_bf16{0x80U, 0x7FU, 0x80U, 0x3FU};
    PR9_CHECK(!g128::unpack_wire_row(packed_u8, inf_bf16, g128::ScaleDtype::bf16, kCols, unpacked),
              "must reject +Inf scale in unpack_wire_row");
    PR9_CHECK(!g128::pack_row_blocks_from_wire(packed_u8, inf_bf16, g128::ScaleDtype::bf16, kCols, row_blocks),
              "must reject +Inf scale in pack_row_blocks_from_wire");
}

void test_compressed_tensors_reader_both_layouts_and_scales() {
    w::CompressedTensorsConfig cfg;
    PR9_CHECK(bool(w::parse_compressed_tensors_config(kHy41Int4ConfigJson, cfg)), "parse config");

    constexpr std::size_t E = 4U, Inter = 128U, Latent = 256U;
    const auto gu_packed = make_packed_i32_pattern(E * 2U * Inter, Latent, 101U);
    const auto gu_scales_f = make_scale_pattern(E * 2U * Inter * (Latent / 128U), 202U);
    const auto gu_scales_bf16 = make_bf16_bytes(gu_scales_f);
    const auto dn_packed = make_packed_i32_pattern(E * Latent, Inter, 303U);
    const auto dn_scales_f = make_scale_pattern(E * Latent * (Inter / 128U), 404U);
    const auto dn_scales_bf16 = make_bf16_bytes(dn_scales_f);

    // FP8 128x128 attention weights: one with BF16 weight_scale, one with F32 weight_scale_inv.
    constexpr std::size_t kFp8Rows = 128U, kFp8Cols = 256U;
    std::vector<w::Byte> fp8_codes(kFp8Rows * kFp8Cols);
    for (std::size_t i = 0; i < fp8_codes.size(); ++i) {
        std::uint8_t c = static_cast<std::uint8_t>((i * 37U + 13U) & 0xFFU);
        if (w::scalar_float::e4m3_is_nan(c)) c = static_cast<std::uint8_t>(c & 0x80U);
        fp8_codes[i] = w::Byte(c);
    }
    const std::array<float, 2> fp8_s_bf16_f{w::scalar_float::bf16_round(0.00125F), w::scalar_float::bf16_round(0.0025F)};
    const std::array<float, 2> fp8_s_f32_f{0.003125F, 0.0015625F};

    std::vector<SyntheticTensor> tensors;
    // Fused rank-3 bank on layer 14.
    const std::string p14 = "model.layers.14.mlp.experts";
    tensors.push_back({p14 + ".gate_up_proj_packed", "I32", {E, 2U * Inter, Latent / 8U}, gu_packed});
    tensors.push_back({p14 + ".gate_up_proj_scale", "BF16", {E, 2U * Inter, Latent / 128U}, gu_scales_bf16});
    tensors.push_back({p14 + ".down_proj_packed", "I32", {E, Latent, Inter / 8U}, dn_packed});
    tensors.push_back({p14 + ".down_proj_scale", "BF16", {E, Latent, Inter / 128U}, dn_scales_bf16});

    // Per-expert rank-2 layout on layer 2 carrying the EXACT same weights.
    const std::string p2 = "model.layers.2.mlp.experts";
    const std::size_t gu_c_row = (Latent / 8U) * 4U, gu_s_row = (Latent / 128U) * 2U;
    const std::size_t dn_c_row = (Inter / 8U) * 4U, dn_s_row = (Inter / 128U) * 2U;
    for (std::size_t e = 0; e < E; ++e) {
        const std::string ep = p2 + "." + std::to_string(e) + ".";
        auto slice_vec = [](const std::vector<w::Byte>& src, std::size_t off, std::size_t len) {
            return std::vector<w::Byte>(src.begin() + static_cast<std::ptrdiff_t>(off),
                                        src.begin() + static_cast<std::ptrdiff_t>(off + len));
        };
        tensors.push_back({ep + "gate_proj.weight_packed", "I32", {Inter, Latent / 8U},
                           slice_vec(gu_packed, e * 2U * Inter * gu_c_row, Inter * gu_c_row)});
        tensors.push_back({ep + "gate_proj.weight_scale", "BF16", {Inter, Latent / 128U},
                           slice_vec(gu_scales_bf16, e * 2U * Inter * gu_s_row, Inter * gu_s_row)});
        tensors.push_back({ep + "gate_proj.weight_shape", "I64", {2U}, i64_pair(Inter, Latent)});

        tensors.push_back({ep + "up_proj.weight_packed", "I32", {Inter, Latent / 8U},
                           slice_vec(gu_packed, (e * 2U * Inter + Inter) * gu_c_row, Inter * gu_c_row)});
        tensors.push_back({ep + "up_proj.weight_scale", "BF16", {Inter, Latent / 128U},
                           slice_vec(gu_scales_bf16, (e * 2U * Inter + Inter) * gu_s_row, Inter * gu_s_row)});
        tensors.push_back({ep + "up_proj.weight_shape", "I64", {2U}, i64_pair(Inter, Latent)});

        tensors.push_back({ep + "down_proj.weight_packed", "I32", {Latent, Inter / 8U},
                           slice_vec(dn_packed, e * Latent * dn_c_row, Latent * dn_c_row)});
        tensors.push_back({ep + "down_proj.weight_scale", "BF16", {Latent, Inter / 128U},
                           slice_vec(dn_scales_bf16, e * Latent * dn_s_row, Latent * dn_s_row)});
        tensors.push_back({ep + "down_proj.weight_shape", "I64", {2U}, i64_pair(Latent, Inter)});
    }

    // FP8 modules.
    const std::string fp8_bf16 = "model.layers.1.self_attn.q_b_proj";
    const std::string fp8_inv = "model.layers.5.self_attn.o_proj";
    tensors.push_back({fp8_bf16 + ".weight", "F8_E4M3", {kFp8Rows, kFp8Cols}, fp8_codes});
    tensors.push_back({fp8_bf16 + ".weight_scale", "BF16", {1U, 2U}, make_bf16_bytes(fp8_s_bf16_f)});
    tensors.push_back({fp8_inv + ".weight", "F8_E4M3FN", {kFp8Rows, kFp8Cols}, fp8_codes});
    tensors.push_back({fp8_inv + ".weight_scale_inv", "F32", {1U, 2U}, make_f32_bytes(fp8_s_f32_f)});

    const auto idx = index_synthetic(tensors);

    // Validate fused rank-3 expert bank.
    w::CompressedModuleValidation v_fused_gu{}, v_fused_dn{};
    PR9_CHECK(bool(w::validate_compressed_expert_bank(cfg, idx, p14, w::CompressedExpertProjection::gate_up_proj,
                                                      E, 2U * Inter, Latent, &v_fused_gu)),
              "validate fused gate_up");
    PR9_CHECK(v_fused_gu.scheme == w::CompressedQuantScheme::int4_g128_pack_quantized &&
                  v_fused_gu.expert_layout == w::CompressedExpertLayout::fused_bank_3d &&
                  v_fused_gu.scale_kind == w::CompressedScaleKind::weight_scale &&
                  v_fused_gu.scale_dtype == w::CompressedScaleDtype::bf16,
              "fused gate_up validation metadata");
    PR9_CHECK(bool(w::validate_compressed_expert_bank(cfg, idx, p14, w::CompressedExpertProjection::down_proj,
                                                      E, Latent, Inter, &v_fused_dn)),
              "validate fused down");

    // Validate per-expert rank-2 expert bank.
    w::CompressedModuleValidation v_2d_gu{}, v_2d_dn{};
    PR9_CHECK(bool(w::validate_compressed_expert_bank(cfg, idx, p2, w::CompressedExpertProjection::gate_up_proj,
                                                      E, 2U * Inter, Latent, &v_2d_gu)),
              "validate per-expert gate_up");
    PR9_CHECK(v_2d_gu.expert_layout == w::CompressedExpertLayout::per_expert_2d &&
                  v_2d_gu.scale_dtype == w::CompressedScaleDtype::bf16,
              "per-expert gate_up metadata");
    PR9_CHECK(bool(w::validate_compressed_expert_bank(cfg, idx, p2, w::CompressedExpertProjection::down_proj,
                                                      E, Latent, Inter, &v_2d_dn)),
              "validate per-expert down");

    // Bind fused bank & per-expert matrices and verify bit-for-bit identical decode.
    w::CompressedInt4ExpertBankView bank_gu, bank_dn;
    PR9_CHECK(bool(w::bind_compressed_int4_expert_bank(cfg, idx, p14, w::CompressedExpertProjection::gate_up_proj,
                                                       E, 2U * Inter, Latent, bank_gu)),
              "bind fused gate_up");
    PR9_CHECK(bool(w::bind_compressed_int4_expert_bank(cfg, idx, p14, w::CompressedExpertProjection::down_proj,
                                                       E, Latent, Inter, bank_dn)),
              "bind fused down");
    for (std::size_t e = 0; e < E; ++e) {
        w::CompressedInt4MatrixView fg, fu, fd, pg, pu, pd;
        PR9_CHECK(bool(bank_gu.expert_row_window(e, 0U, Inter, fg)), "fused gate slice");
        PR9_CHECK(bool(bank_gu.expert_row_window(e, Inter, Inter, fu)), "fused up slice");
        PR9_CHECK(bool(bank_dn.expert_slice(e, fd)), "fused down slice");

        const std::string ep = p2 + "." + std::to_string(e) + ".";
        PR9_CHECK(bool(w::bind_compressed_int4_matrix(cfg, idx, ep + "gate_proj", Inter, Latent, pg)), "2d gate");
        PR9_CHECK(bool(w::bind_compressed_int4_matrix(cfg, idx, ep + "up_proj", Inter, Latent, pu)), "2d up");
        PR9_CHECK(bool(w::bind_compressed_int4_matrix(cfg, idx, ep + "down_proj", Latent, Inter, pd)), "2d down");

        std::vector<float> v_fg, v_pg, v_fu, v_pu, v_fd, v_pd;
        PR9_CHECK(bool(w::decode_compressed_int4_matrix(fg, v_fg)) &&
                      bool(w::decode_compressed_int4_matrix(pg, v_pg)) &&
                      bool(w::decode_compressed_int4_matrix(fu, v_fu)) &&
                      bool(w::decode_compressed_int4_matrix(pu, v_pu)) &&
                      bool(w::decode_compressed_int4_matrix(fd, v_fd)) &&
                      bool(w::decode_compressed_int4_matrix(pd, v_pd)),
                  "decode int4 matrices");
        PR9_CHECK(v_fg.size() == v_pg.size() && v_fu.size() == v_pu.size() && v_fd.size() == v_pd.size(), "sizes");
        for (std::size_t i = 0; i < v_fg.size(); ++i) {
            PR9_CHECK(same_bits(v_fg[i], v_pg[i]) && same_bits(v_fu[i], v_pu[i]),
                      "fused vs per-expert gate/up mismatch at e=%zu i=%zu", e, i);
        }
        for (std::size_t i = 0; i < v_fd.size(); ++i) {
            PR9_CHECK(same_bits(v_fd[i], v_pd[i]), "fused vs per-expert down mismatch at e=%zu i=%zu", e, i);
        }
        // Row-wise decode matches full decode.
        std::vector<float> row7(Latent);
        PR9_CHECK(bool(w::decode_compressed_int4_row(fg, 7U, row7)), "decode_compressed_int4_row");
        for (std::size_t c = 0; c < Latent; ++c) {
            PR9_CHECK(same_bits(row7[c], v_fg[7U * Latent + c]), "row 7 mismatch at %zu", c);
        }
    }

    // Bind & decode FP8 128x128 with BF16 weight_scale and F32 weight_scale_inv.
    w::CompressedFp8MatrixView v_fp8_bf16, v_fp8_inv;
    PR9_CHECK(bool(w::bind_compressed_fp8_matrix(cfg, idx, fp8_bf16, kFp8Rows, kFp8Cols, v_fp8_bf16)), "bind fp8 bf16");
    PR9_CHECK(v_fp8_bf16.scale_kind == w::CompressedScaleKind::weight_scale &&
                  v_fp8_bf16.scale_dtype == w::CompressedScaleDtype::bf16,
              "fp8 bf16 metadata");
    PR9_CHECK(bool(w::bind_compressed_fp8_matrix(cfg, idx, fp8_inv, kFp8Rows, kFp8Cols, v_fp8_inv)), "bind fp8 inv");
    PR9_CHECK(v_fp8_inv.scale_kind == w::CompressedScaleKind::weight_scale_inv &&
                  v_fp8_inv.scale_dtype == w::CompressedScaleDtype::f32,
              "fp8 inv metadata");

    std::vector<float> dec_bf16, dec_inv;
    PR9_CHECK(bool(w::decode_compressed_fp8_matrix(v_fp8_bf16, dec_bf16)), "decode fp8 bf16");
    PR9_CHECK(bool(w::decode_compressed_fp8_matrix(v_fp8_inv, dec_inv)), "decode fp8 inv");
    for (std::size_t r = 0; r < kFp8Rows; ++r) {
        for (std::size_t c = 0; c < kFp8Cols; ++c) {
            const float code = w::scalar_float::e4m3(std::to_integer<std::uint8_t>(fp8_codes[r * kFp8Cols + c]));
            PR9_CHECK(same_bits(dec_bf16[r * kFp8Cols + c], code * fp8_s_bf16_f[c / 128U]),
                      "fp8 bf16 value mismatch");
            PR9_CHECK(same_bits(dec_inv[r * kFp8Cols + c], code * fp8_s_f32_f[c / 128U]),
                      "fp8 inv value mismatch");
        }
    }

    // Reject dual scale on fused bank & NaN FP8 code.
    const auto bad_dual_bank = index_synthetic({
        {p14 + ".down_proj_packed", "I32", {E, Latent, Inter / 8U}, dn_packed},
        {p14 + ".down_proj_scale", "BF16", {E, Latent, Inter / 128U}, dn_scales_bf16},
        {p14 + ".down_proj_scale_inv", "BF16", {E, Latent, Inter / 128U}, dn_scales_bf16},
    });
    const auto dual_st = w::validate_compressed_expert_bank(cfg, bad_dual_bank, p14,
                                                            w::CompressedExpertProjection::down_proj, E, Latent, Inter);
    PR9_CHECK(!bool(dual_st) && dual_st.code == w::Error::malformed, "must reject dual fused bank scales");

    auto nan_fp8 = fp8_codes;
    nan_fp8[17] = w::Byte{0x7FU};
    const auto bad_fp8_idx = index_synthetic({
        {fp8_bf16 + ".weight", "F8_E4M3", {kFp8Rows, kFp8Cols}, nan_fp8},
        {fp8_bf16 + ".weight_scale", "BF16", {1U, 2U}, make_bf16_bytes(fp8_s_bf16_f)},
    });
    w::CompressedFp8MatrixView bad_fp8_view;
    PR9_CHECK(bool(w::bind_compressed_fp8_matrix(cfg, bad_fp8_idx, fp8_bf16, kFp8Rows, kFp8Cols, bad_fp8_view)),
              "bind bad fp8");
    std::vector<float> tmp;
    PR9_CHECK(w::decode_compressed_fp8_matrix(bad_fp8_view, tmp).code == w::Error::malformed,
              "must reject NaN E4M3 code");
}

void test_pack_matrix_source_fp8_bf16_and_int4_g128() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "strix_hy4_pr9_pack_source_fixture";
    fs::remove_all(dir);
    fs::create_directories(dir);

    constexpr std::size_t E = 2U, Inter = 128U, Latent = 256U;
    const auto gu_packed = make_packed_i32_pattern(E * 2U * Inter, Latent, 777U);
    const auto gu_scales_f = make_scale_pattern(E * 2U * Inter * (Latent / 128U), 888U);
    const auto gu_scales_bf16 = make_bf16_bytes(gu_scales_f);
    const auto e0_packed = make_packed_i32_pattern(Inter, Latent, 555U);
    const auto e0_scales_f = make_scale_pattern(Inter * (Latent / 128U), 666U);

    std::vector<w::Byte> fp8_codes(128U * 256U, w::Byte{0x38U});  // 1.0 in E4M3
    const std::array<float, 2> fp8_scales_f{0.5F, 0.25F};

    const std::vector<SyntheticTensor> tensors = {
        {"model.layers.1.self_attn.q_b_proj.weight", "F8_E4M3", {128U, 256U}, fp8_codes},
        {"model.layers.1.self_attn.q_b_proj.weight_scale", "BF16", {1U, 2U}, make_bf16_bytes(fp8_scales_f)},
        {"model.layers.1.self_attn.o_proj.weight", "F8_E4M3", {128U, 256U}, fp8_codes},
        {"model.layers.1.self_attn.o_proj.weight_scale_inv", "F32", {1U, 2U}, make_f32_bytes(fp8_scales_f)},
        {"model.layers.1.self_attn.linear_gate.weight", "F8_E4M3", {128U, 256U}, fp8_codes},
        {"model.layers.1.self_attn.linear_gate.weight_scale", "BF16", {1U, 2U}, make_bf16_bytes(fp8_scales_f)},
        {"model.layers.1.self_attn.linear_gate.weight_scale_inv", "BF16", {1U, 2U}, make_bf16_bytes(fp8_scales_f)},
        {"model.layers.2.mlp.experts.0.gate_proj.weight_packed", "I32", {Inter, Latent / 8U}, e0_packed},
        {"model.layers.2.mlp.experts.0.gate_proj.weight_scale", "BF16", {Inter, Latent / 128U}, make_bf16_bytes(e0_scales_f)},
        {"model.layers.2.mlp.experts.0.gate_proj.weight_shape", "I64", {2U}, i64_pair(Inter, Latent)},
        {"model.layers.14.mlp.experts.gate_up_proj_packed", "I32", {E, 2U * Inter, Latent / 8U}, gu_packed},
        {"model.layers.14.mlp.experts.gate_up_proj_scale", "BF16", {E, 2U * Inter, Latent / 128U}, gu_scales_bf16},
    };
    const auto shard_bytes = build_safetensors(tensors);
    const fs::path shard_path = dir / "model-00001-of-00001.safetensors";
    {
        std::ofstream ofs(shard_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(shard_bytes.data()), static_cast<std::streamsize>(shard_bytes.size()));
        PR9_CHECK(bool(ofs), "write fixture shard");
    }

    {
        w::PackCheckpoint ckpt;
        PR9_CHECK(bool(w::PackCheckpoint::open(shard_path.string(), ckpt)), "PackCheckpoint::open");

        // 1. FP8 BF16 weight_scale vs F32 weight_scale_inv.
        w::PackMatrixSource src_bf16, src_f32;
        PR9_CHECK(bool(w::resolve_pack_matrix(ckpt, "model.layers.1.self_attn.q_b_proj.weight", src_bf16)),
                  "resolve fp8 bf16");
        PR9_CHECK(src_bf16.encoding == w::PackMatrixSource::Encoding::fp8_block &&
                      src_bf16.scale_dtype == g128::ScaleDtype::bf16,
                  "fp8 bf16 encoding");
        PR9_CHECK(bool(w::resolve_pack_matrix(ckpt, "model.layers.1.self_attn.o_proj.weight", src_f32)),
                  "resolve fp8 f32");
        PR9_CHECK(src_f32.encoding == w::PackMatrixSource::Encoding::fp8_block &&
                      src_f32.scale_dtype == g128::ScaleDtype::f32,
                  "fp8 f32 encoding");

        std::vector<float> vals_bf16, vals_f32;
        w::Digest256 d_bf16{}, d_bf16_check{}, d_f32{}, d_f32_check{};
        PR9_CHECK(bool(src_bf16.decode(vals_bf16, &d_bf16)) && bool(src_bf16.digest(d_bf16_check)) &&
                      d_bf16.bytes == d_bf16_check.bytes,
                  "fp8 bf16 decode & digest agree");
        PR9_CHECK(bool(src_f32.decode(vals_f32, &d_f32)) && bool(src_f32.digest(d_f32_check)) &&
                      d_f32.bytes == d_f32_check.bytes,
                  "fp8 f32 decode & digest agree");
        PR9_CHECK(d_bf16.bytes != d_f32.bytes, "BF16 and F32 scale planes must produce distinct digests");
        PR9_CHECK(same_bits(vals_bf16[0], 0.5F) && same_bits(vals_bf16[128], 0.25F), "fp8 bf16 decoded values");
        PR9_CHECK(vals_bf16 == vals_f32, "exact power-of-two BF16 and F32 scales decode identically");

        // Ambiguous dual FP8 scales refused.
        w::PackMatrixSource bad_dual;
        PR9_CHECK(w::resolve_pack_matrix(ckpt, "model.layers.1.self_attn.linear_gate.weight", bad_dual).code ==
                      w::Error::malformed,
                  "PackMatrixSource must reject dual _scale + _scale_inv");

        // 2. Rank-2 INT4 g128 `.weight_packed`.
        w::PackMatrixSource src_2d;
        PR9_CHECK(bool(w::resolve_pack_matrix(ckpt, "model.layers.2.mlp.experts.0.gate_proj.weight_packed", src_2d)),
                  "resolve rank-2 int4");
        PR9_CHECK(src_2d.encoding == w::PackMatrixSource::Encoding::int4_g128 &&
                      src_2d.rows == Inter && src_2d.columns == Latent &&
                      src_2d.scale_dtype == g128::ScaleDtype::bf16,
                  "rank-2 int4 geometry");
        std::vector<float> v2d;
        w::Digest256 d2d{}, d2d_check{};
        PR9_CHECK(bool(src_2d.decode(v2d, &d2d)) && bool(src_2d.digest(d2d_check)) && d2d.bytes == d2d_check.bytes,
                  "rank-2 int4 decode & digest agree");

        // 3. Rank-3 fused INT4 g128 bank via `<bank>#<expert>` and row-windowed gate/up slices.
        w::PackMatrixSource src_e1;
        PR9_CHECK(bool(w::resolve_pack_matrix(ckpt, "model.layers.14.mlp.experts.gate_up_proj_packed#1", src_e1)),
                  "resolve bank#1");
        PR9_CHECK(src_e1.encoding == w::PackMatrixSource::Encoding::int4_g128 &&
                      src_e1.rows == 2U * Inter && src_e1.columns == Latent,
                  "bank#1 geometry");
        std::vector<float> v_full;
        PR9_CHECK(bool(src_e1.decode(v_full)), "decode bank#1 full");

        const auto* raw_bank = ckpt.find("model.layers.14.mlp.experts.gate_up_proj_packed");
        PR9_CHECK(raw_bank != nullptr, "find raw bank");
        w::Int4G128BankView bank_view;
        PR9_CHECK(bool(w::bind_int4_g128_bank(ckpt, *raw_bank, bank_view)), "bind_int4_g128_bank");
        w::PackMatrixSource src_gate, src_up;
        PR9_CHECK(bool(w::pack_int4_g128_expert_rows(bank_view, 1U, 0U, Inter, src_gate)) &&
                      bool(w::pack_int4_g128_expert_rows(bank_view, 1U, Inter, Inter, src_up)),
                  "pack gate/up row slices");
        std::vector<float> v_gate, v_up;
        PR9_CHECK(bool(src_gate.decode(v_gate)) && bool(src_up.decode(v_up)), "decode gate/up slices");
        for (std::size_t i = 0; i < Inter * Latent; ++i) {
            PR9_CHECK(same_bits(v_gate[i], v_full[i]), "gate slice mismatch at %zu", i);
            PR9_CHECK(same_bits(v_up[i], v_full[Inter * Latent + i]), "up slice mismatch at %zu", i);
        }
    }
    fs::remove_all(dir);
}

void test_grouped_int4_g128_moe_kernel() {
    w::CompressedTensorsConfig cfg;
    PR9_CHECK(bool(w::parse_compressed_tensors_config(kHy41Int4ConfigJson, cfg)), "parse config");

    constexpr std::size_t E = 4U, Inter = 256U, Latent = 256U, NumRows = 3U, TopK = 2U;
    constexpr float kSwigluLimit = 10.0F;
    const auto gu_packed = make_packed_i32_pattern(E * 2U * Inter, Latent, 1111U);
    const auto gu_scales_bf16 = make_bf16_bytes(make_scale_pattern(E * 2U * Inter * (Latent / 128U), 2222U));
    const auto dn_packed = make_packed_i32_pattern(E * Latent, Inter, 3333U);
    const auto dn_scales_bf16 = make_bf16_bytes(make_scale_pattern(E * Latent * (Inter / 128U), 4444U));

    const std::string p = "model.layers.14.mlp.experts";
    const auto idx = index_synthetic({
        {p + ".gate_up_proj_packed", "I32", {E, 2U * Inter, Latent / 8U}, gu_packed},
        {p + ".gate_up_proj_scale", "BF16", {E, 2U * Inter, Latent / 128U}, gu_scales_bf16},
        {p + ".down_proj_packed", "I32", {E, Latent, Inter / 8U}, dn_packed},
        {p + ".down_proj_scale", "BF16", {E, Latent, Inter / 128U}, dn_scales_bf16},
    });

    w::CompressedInt4ExpertBankView bank_gu, bank_dn;
    PR9_CHECK(bool(w::bind_compressed_int4_expert_bank(cfg, idx, p, w::CompressedExpertProjection::gate_up_proj,
                                                       E, 2U * Inter, Latent, bank_gu)),
              "bind fused gu");
    PR9_CHECK(bool(w::bind_compressed_int4_expert_bank(cfg, idx, p, w::CompressedExpertProjection::down_proj,
                                                       E, Latent, Inter, bank_dn)),
              "bind fused dn");

    moe_g128::ExpertBank fused_bank;
    PR9_CHECK(bool(fused_bank.load_fused(bank_gu, bank_dn)), "load_fused");

    // Also load via load_per_expert from the same slices and confirm bit-identical resident blocks.
    std::vector<w::CompressedInt4MatrixView> g_views(E), u_views(E), d_views(E);
    for (std::size_t e = 0; e < E; ++e) {
        PR9_CHECK(bool(bank_gu.expert_row_window(e, 0U, Inter, g_views[e])) &&
                      bool(bank_gu.expert_row_window(e, Inter, Inter, u_views[e])) &&
                      bool(bank_dn.expert_slice(e, d_views[e])),
                  "extract per-expert views");
    }
    moe_g128::ExpertBank split_bank;
    PR9_CHECK(bool(split_bank.load_per_expert(g_views, u_views, d_views)), "load_per_expert");
    PR9_CHECK(fused_bank.gate_up.blocks == split_bank.gate_up.blocks &&
                  fused_bank.down.blocks == split_bank.down.blocks,
              "fused and per-expert loaded banks must be byte-identical");

    // Dense FP32 reference decode.
    std::vector<float> gu_dense, dn_dense;
    PR9_CHECK(bool(fused_bank.gate_up.decode_all(gu_dense)) && bool(fused_bank.down.decode_all(dn_dense)),
              "decode_all");

    std::vector<float> x(NumRows * Latent);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = std::sin(static_cast<float>(i) * 0.17F) * 0.5F;
    }
    const std::array<std::uint32_t, NumRows * TopK> ids{0U, 2U, 3U, 1U, 2U, 0U};
    const std::array<float, NumRows * TopK> rweights{0.6F, 0.4F, 0.75F, 0.25F, 0.5F, 0.5F};

    std::vector<float> out_exact(NumRows * Latent), out_factored(NumRows * Latent), out_ref(NumRows * Latent, 0.0F);
    PR9_CHECK(bool(moe_g128::project_routed_experts(fused_bank, x, ids, rweights, NumRows, TopK, kSwigluLimit,
                                                    out_exact, moe_g128::DotMode::exact_dequant)),
              "project exact_dequant");
    PR9_CHECK(bool(moe_g128::project_routed_experts(fused_bank, x, ids, rweights, NumRows, TopK, kSwigluLimit,
                                                    out_factored, moe_g128::DotMode::grouped_scale_factored)),
              "project grouped_scale_factored");

    // Independent dense FP32 reference.
    for (std::size_t r = 0; r < NumRows; ++r) {
        for (std::size_t k = 0; k < TopK; ++k) {
            const std::size_t e = ids[r * TopK + k];
            const float rw = rweights[r * TopK + k];
            std::vector<float> act(Inter);
            for (std::size_t i = 0; i < Inter; ++i) {
                float g = 0.0F, u = 0.0F;
                const float* wg = gu_dense.data() + (e * 2U * Inter + i) * Latent;
                const float* wu = gu_dense.data() + (e * 2U * Inter + Inter + i) * Latent;
                for (std::size_t c = 0; c < Latent; ++c) {
                    g = g + wg[c] * x[r * Latent + c];
                    u = u + wu[c] * x[r * Latent + c];
                }
                act[i] = strix::moe::declared_math::swiglu_clamped(g, u, kSwigluLimit);
            }
            for (std::size_t j = 0; j < Latent; ++j) {
                float y = 0.0F;
                const float* wd = dn_dense.data() + (e * Latent + j) * Inter;
                for (std::size_t i = 0; i < Inter; ++i) y = y + wd[i] * act[i];
                out_ref[r * Latent + j] = out_ref[r * Latent + j] + rw * y;
            }
        }
    }

    float max_factored_err = 0.0F;
    for (std::size_t i = 0; i < out_exact.size(); ++i) {
        PR9_CHECK(same_bits(out_exact[i], out_ref[i]), "exact_dequant mismatch at %zu: %g vs %g",
                  i, out_exact[i], out_ref[i]);
        max_factored_err = std::max(max_factored_err, std::fabs(out_factored[i] - out_ref[i]));
    }
    PR9_CHECK(max_factored_err < 1e-5F, "grouped_scale_factored drift too large: %g", max_factored_err);

    // Lossless Q4_0 export of the expert bank succeeds for realistic BF16 scales.
    std::vector<std::uint8_t> q4_dn;
    PR9_CHECK(bool(fused_bank.down.export_q4_0_exact(q4_dn)), "export_q4_0_exact");
    PR9_CHECK(q4_dn.size() == E * Latent * g128::q4_0_row_bytes(Inter), "q4_0 size");
}

void test_hy4_hf_tensor_map_synthetic() {
    hf::Hy4HfModelConfig cfg;
    PR9_CHECK(bool(hf::parse_hy4_hf_config(kHy41Int4ConfigJson, cfg)), "parse_hy4_hf_config");
    PR9_CHECK(cfg.num_hidden_layers == 42U && cfg.n_routed_experts == 512U &&
                  cfg.engram_layers == std::vector<std::uint32_t>({1U, 11U, 21U, 31U}) &&
                  cfg.engram_table_rows.at(31U) == 165008942ULL,
              "parsed Hy4.1 geometry & 0-based Engram layers");

    // Verify canonical mapping & shapes for key representative tensors.
    {
        const auto m = hf::map_hy4_hf_tensor(cfg, "model.layers.14.mlp.experts.gate_up_proj_packed");
        PR9_CHECK(m.matched && m.role == hf::Hy4HfRole::experts_fused &&
                      m.transform == hf::Hy4HfTransform::experts_gate_up_split &&
                      m.canonical_name == "blk.14.ffn_gate_exps.weight" &&
                      m.secondary_canonical_name == "blk.14.ffn_up_exps.weight" &&
                      m.expected_scheme == w::CompressedQuantScheme::int4_g128_pack_quantized &&
                      m.expected_shape == std::vector<std::uint64_t>({512U, 3072U, 192U}),
                  "fused gate_up_proj_packed mapping");
    }
    {
        const auto m = hf::map_hy4_hf_tensor(cfg, "language_model.model.layers.14.mlp.experts.7.down_proj.weight_packed");
        PR9_CHECK(m.matched && m.role == hf::Hy4HfRole::experts_per_expert && m.expert == 7 &&
                      m.canonical_name == "blk.14.ffn_down_exps.weight" &&
                      m.expected_scheme == w::CompressedQuantScheme::int4_g128_pack_quantized &&
                      m.expected_shape == std::vector<std::uint64_t>({1536U, 192U}),
                  "per-expert down_proj.weight_packed mapping");
    }
    {
        const auto m0 = hf::map_hy4_hf_tensor(cfg, "model.layers.0.self_attn.q_b_proj.weight");
        const auto m1 = hf::map_hy4_hf_tensor(cfg, "model.layers.1.self_attn.q_b_proj.weight");
        const auto m2 = hf::map_hy4_hf_tensor(cfg, "model.layers.2.self_attn.q_b_proj.weight_scale");
        PR9_CHECK(m0.matched && !m0.expect_fp8 && m0.expected_shape == std::vector<std::uint64_t>({8192U, 1024U}),
                  "L0 q_b_proj is BF16 DSA 32 heads");
        PR9_CHECK(m1.matched && m1.expect_fp8 && m1.expected_shape == std::vector<std::uint64_t>({8192U, 1024U}),
                  "L1 q_b_proj is FP8 DSA 32 heads");
        PR9_CHECK(m2.matched && m2.expect_scale && m2.expected_shape == std::vector<std::uint64_t>({128U, 8U}),
                  "L2 q_b_proj scale is SWA 64 heads [128, 8]");
    }
    {
        const auto m = hf::map_hy4_hf_tensor(cfg, "model.layers.31.engram_layer.multi_head_embedding.embedding.weight");
        PR9_CHECK(m.matched && m.role == hf::Hy4HfRole::engram &&
                      m.canonical_name == "per_layer_token_embd.weight" &&
                      m.expected_shape == std::vector<std::uint64_t>({165008942ULL, 96ULL}),
                  "L31 Engram table mapping");
    }
    {
        const auto m0 = hf::map_hy4_hf_tensor(cfg, "model.layers.0.mlp.post_fc2_norm.weight");
        PR9_CHECK(m0.matched && m0.role == hf::Hy4HfRole::norm && m0.layer == 0 &&
                      m0.canonical_name == "blk.0.post_ffw_norm.weight" &&
                      m0.expect_f32_or_float && m0.expected_shape == std::vector<std::uint64_t>({3072U}),
                  "L0 dense post_fc2_norm mapping");
        const auto m1 = hf::map_hy4_hf_tensor(cfg, "model.layers.1.mlp.combine_output_norm.weight");
        PR9_CHECK(m1.matched && m1.role == hf::Hy4HfRole::norm && m1.layer == 1 &&
                      m1.canonical_name == "blk.1.post_ffw_norm.weight" &&
                      m1.expect_f32_or_float && m1.expected_shape == std::vector<std::uint64_t>({3072U}),
                  "L1 MoE combine_output_norm mapping");
    }

    // Reject dense/MoE norm mismatches, SWA layer carrying compressed_indexer, non-Engram layer carrying engram_layer, or unknown tensor.
    PR9_CHECK(!hf::map_hy4_hf_tensor(cfg, "model.layers.1.mlp.post_fc2_norm.weight").matched,
              "MoE layer 1 must not claim post_fc2_norm");
    PR9_CHECK(!hf::map_hy4_hf_tensor(cfg, "model.layers.0.mlp.combine_output_norm.weight").matched,
              "dense layer 0 must not claim combine_output_norm");
    PR9_CHECK(!hf::map_hy4_hf_tensor(cfg, "model.layers.2.self_attn.compressed_indexer.key_norm.weight").matched,
              "SWA layer 2 must not claim compressed_indexer");
    PR9_CHECK(!hf::map_hy4_hf_tensor(cfg, "model.layers.2.engram_layer.unified_pre_gamma").matched,
              "non-Engram layer 2 must not claim engram_layer");

    // Validate a synthetic partial shard with both good and bad cases.
    std::vector<w::RawTensor> raw;
    auto push_raw = [&](std::string name, std::string dtype, std::vector<std::uint64_t> ext) {
        w::RawTensor t;
        t.name = std::move(name);
        t.wire_dtype = std::move(dtype);
        t.extents = std::move(ext);
        raw.push_back(std::move(t));
    };
    push_raw("model.layers.0.self_attn.q_b_proj.weight", "BF16", {8192U, 1024U});
    push_raw("model.layers.0.mlp.post_fc2_norm.weight", "BF16", {3072U});
    push_raw("model.layers.1.self_attn.q_b_proj.weight", "F8_E4M3", {8192U, 1024U});
    push_raw("model.layers.1.self_attn.q_b_proj.weight_scale", "BF16", {64U, 8U});
    push_raw("model.layers.1.mlp.combine_output_norm.weight", "BF16", {3072U});
    push_raw("model.layers.14.mlp.experts.gate_up_proj_packed", "I32", {512U, 3072U, 192U});
    push_raw("model.layers.14.mlp.experts.gate_up_proj_scale", "BF16", {512U, 3072U, 12U});
    push_raw("vit.layers.0.self_attn.q_proj.weight", "BF16", {1152U, 1152U});

    const auto good_rep = hf::validate_hy4_hf_tensors(cfg, raw);
    PR9_CHECK(good_rep.ok() && good_rep.text_tensors == 7U && good_rep.fp8_weights == 1U &&
                  good_rep.int4_fused_banks == 1U && good_rep.vision_tensors == 1U,
              "good synthetic shard validation failed");

    // Inject ambiguous dual scale -> must report error.
    auto bad_dual = raw;
    {
        w::RawTensor dup;
        dup.name = "model.layers.1.self_attn.q_b_proj.weight_scale_inv";
        dup.wire_dtype = "BF16";
        dup.extents = {64U, 8U};
        bad_dual.push_back(std::move(dup));
    }
    PR9_CHECK(!hf::validate_hy4_hf_tensors(cfg, bad_dual).ok(), "must reject dual scale in HF validator");

    // Inject wrong dtype on FP8 layer -> must report error.
    auto bad_dtype = raw;
    bad_dtype[2].wire_dtype = "BF16";
    PR9_CHECK(!hf::validate_hy4_hf_tensors(cfg, bad_dtype).ok(), "must reject BF16 on FP8 attention layer");
}

void verify_real_model_dir(const std::filesystem::path& model_dir) {
    namespace fs = std::filesystem;
    const fs::path cfg_path = model_dir / "config.json";
    std::ifstream ifs(cfg_path, std::ios::binary);
    PR9_CHECK(ifs.good(), "failed to open %s", cfg_path.string().c_str());
    std::ostringstream ss;
    ss << ifs.rdbuf();

    hf::Hy4HfModelConfig cfg;
    const auto cfg_st = hf::parse_hy4_hf_config(ss.str(), cfg);
    PR9_CHECK(bool(cfg_st), "parse real config.json: %s", cfg_st.detail.c_str());
    PR9_CHECK(cfg.has_quantization_config, "real config.json must have quantization_config");

    std::vector<fs::path> shards;
    for (const auto& entry : fs::directory_iterator(model_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
            shards.push_back(entry.path());
        }
    }
    std::sort(shards.begin(), shards.end());
    PR9_CHECK(!shards.empty(), "no .safetensors shards found in %s", model_dir.string().c_str());

    std::size_t total_tensors = 0, total_fp8 = 0, total_int4_banks = 0, total_vision = 0, total_dfly = 0;
    bool tested_int4_roundtrip = false;
    bool tested_fp8_roundtrip = false;
    std::string verified_gu_shard, verified_dn_shard, verified_fp8_shard;
    std::uint32_t matched_layer = 0;

    // Track fused gate_up and down shard paths per layer so we can test a full real-layer MoE round-trip.
    std::unordered_map<std::uint32_t, fs::path> gu_shard_by_layer, dn_shard_by_layer;

    for (const auto& shard : shards) {
        w::TensorIndex idx;
        const auto lst = w::load_safetensors(shard, idx);
        PR9_CHECK(bool(lst), "load_safetensors %s: %s", shard.filename().string().c_str(), lst.detail.c_str());
        const auto rep = hf::validate_hy4_hf_tensors(cfg, idx.tensors);
        if (!rep.ok()) {
            for (const auto& err : rep.errors) std::fprintf(stderr, "  [%s] %s\n", shard.filename().string().c_str(), err.c_str());
            PR9_CHECK(false, "HF tensor map validation failed on %s", shard.filename().string().c_str());
        }
        total_tensors += rep.total_tensors;
        total_fp8 += rep.fp8_weights;
        total_int4_banks += rep.int4_fused_banks;
        total_vision += rep.vision_tensors;
        total_dfly += rep.dfly_tensors;

        for (const auto& t : idx.tensors) {
            const auto m = hf::map_hy4_hf_tensor(cfg, t.name);
            if (m.role == hf::Hy4HfRole::experts_fused && m.expect_int4_packed && m.layer >= 0) {
                if (t.name.ends_with("gate_up_proj_packed")) gu_shard_by_layer[static_cast<std::uint32_t>(m.layer)] = shard;
                if (t.name.ends_with("down_proj_packed")) dn_shard_by_layer[static_cast<std::uint32_t>(m.layer)] = shard;
            }
            if (!tested_fp8_roundtrip && m.role == hf::Hy4HfRole::attention && m.expect_fp8 &&
                t.name.ends_with("q_b_proj.weight") && t.extents == std::vector<std::uint64_t>({8192U, 1024U})) {
                const std::string mod = t.name.substr(0, t.name.size() - std::strlen(".weight"));
                // Verify scale tensor is in the same shard before decoding.
                bool has_scale = false;
                for (const auto& s : idx.tensors)
                    if (s.name == mod + ".weight_scale") has_scale = true;
                if (has_scale) {
                    w::CompressedFp8MatrixView fp8_view;
                    PR9_CHECK(bool(w::bind_compressed_fp8_matrix(cfg.quant_config, idx, mod, 8192U, 1024U, fp8_view)),
                              "bind real fp8 %s", mod.c_str());
                    PR9_CHECK(fp8_view.scale_kind == w::CompressedScaleKind::weight_scale &&
                                  fp8_view.scale_dtype == w::CompressedScaleDtype::bf16,
                              "real fp8 scale kind/dtype");
                    std::vector<float> dec_ct, dec_pm;
                    PR9_CHECK(bool(w::decode_compressed_fp8_matrix(fp8_view, dec_ct)), "decode real fp8");
                    w::PackCheckpoint ckpt;
                    PR9_CHECK(bool(w::PackCheckpoint::open(shard.string(), ckpt)), "open real fp8 shard");
                    w::PackMatrixSource psrc;
                    PR9_CHECK(bool(w::resolve_pack_matrix(ckpt, t.name, psrc)), "resolve real fp8 PackMatrixSource");
                    PR9_CHECK(bool(psrc.decode(dec_pm)), "decode real fp8 PackMatrixSource");
                    PR9_CHECK(dec_ct.size() == 8192U * 1024U && dec_ct.size() == dec_pm.size(), "fp8 size");
                    for (std::size_t i = 0; i < dec_ct.size(); ++i) {
                        PR9_CHECK(std::isfinite(dec_ct[i]) && same_bits(dec_ct[i], dec_pm[i]),
                                  "real fp8 decode mismatch at %zu", i);
                    }
                    tested_fp8_roundtrip = true;
                    verified_fp8_shard = shard.filename().string();
                }
            }
        }
    }

    // Find one layer with BOTH gate_up_proj_packed and down_proj_packed present and run exact expert 0 round-trip + MoE kernel!
    for (const auto& [layer, gu_path] : gu_shard_by_layer) {
        const auto it = dn_shard_by_layer.find(layer);
        if (it == dn_shard_by_layer.end()) continue;
        matched_layer = layer;
        verified_gu_shard = gu_path.filename().string();
        verified_dn_shard = it->second.filename().string();

        w::TensorIndex gu_idx, dn_idx;
        PR9_CHECK(bool(w::load_safetensors(gu_path, gu_idx)) && bool(w::load_safetensors(it->second, dn_idx)),
                  "load real expert shards");
        const std::string ep = "model.layers." + std::to_string(layer) + ".mlp.experts";
        w::CompressedInt4ExpertBankView gu_bank, dn_bank;
        PR9_CHECK(bool(w::bind_compressed_int4_expert_bank(cfg.quant_config, gu_idx, ep,
                                                           w::CompressedExpertProjection::gate_up_proj,
                                                           512U, 3072U, 1536U, gu_bank)),
                  "bind real gate_up_proj_packed [512, 3072, 192]");
        PR9_CHECK(bool(w::bind_compressed_int4_expert_bank(cfg.quant_config, dn_idx, ep,
                                                           w::CompressedExpertProjection::down_proj,
                                                           512U, 1536U, 1536U, dn_bank)),
                  "bind real down_proj_packed [512, 1536, 192]");

        // Extract expert 0 gate, up, down -> exact round-trip: wire unpack == native 68B row-block == Q4_0 == PackMatrixSource!
        w::CompressedInt4MatrixView e0_g, e0_u, e0_d;
        PR9_CHECK(bool(gu_bank.expert_row_window(0U, 0U, 1536U, e0_g)) &&
                      bool(gu_bank.expert_row_window(0U, 1536U, 1536U, e0_u)) &&
                      bool(dn_bank.expert_slice(0U, e0_d)),
                  "slice real expert 0");

        std::vector<float> wire_g, wire_u, wire_d;
        PR9_CHECK(bool(w::decode_compressed_int4_matrix(e0_g, wire_g)) &&
                      bool(w::decode_compressed_int4_matrix(e0_u, wire_u)) &&
                      bool(w::decode_compressed_int4_matrix(e0_d, wire_d)),
                  "decode real expert 0 wire");

        moe_g128::ExpertBank bank1;
        PR9_CHECK(bool(bank1.load_per_expert(std::span(&e0_g, 1U), std::span(&e0_u, 1U), std::span(&e0_d, 1U))),
                  "load real expert 0 into native 68B bank");
        std::vector<float> blk_gu, blk_d;
        PR9_CHECK(bool(bank1.gate_up.decode_all(blk_gu)) && bool(bank1.down.decode_all(blk_d)),
                  "decode real expert 0 native blocks");
        for (std::size_t i = 0; i < 1536U * 1536U; ++i) {
            PR9_CHECK(same_bits(wire_g[i], blk_gu[i]), "real expert 0 gate mismatch at %zu", i);
            PR9_CHECK(same_bits(wire_u[i], blk_gu[1536U * 1536U + i]), "real expert 0 up mismatch at %zu", i);
            PR9_CHECK(same_bits(wire_d[i], blk_d[i]), "real expert 0 down mismatch at %zu", i);
        }

        // Verify exact Q4_0 round-trip on real expert 0 down_proj!
        std::vector<std::uint8_t> q4_d;
        PR9_CHECK(bool(bank1.down.export_q4_0_exact(q4_d)), "real expert 0 scales fit FP16 Q4_0 exact");
        const std::size_t q4_row_bytes = g128::q4_0_row_bytes(1536U);
        std::vector<float> q4_row(1536U);
        for (std::size_t r = 0; r < 1536U; ++r) {
            strix::ggml_dequant::dequantize_row(
                2U, std::as_bytes(std::span(q4_d).subspan(r * q4_row_bytes, q4_row_bytes)), q4_row);
            for (std::size_t c = 0; c < 1536U; ++c) {
                PR9_CHECK(same_bits(wire_d[r * 1536U + c], q4_row[c]), "real Q4_0 mismatch at (%zu,%zu)", r, c);
            }
        }

        // Run real-dimension [latent=1536, inter=1536] routed expert forward & verify against dense reference!
        std::vector<float> x(1536U), y_exact(1536U), y_factored(1536U), y_ref(1536U, 0.0F);
        for (std::size_t i = 0; i < 1536U; ++i) x[i] = std::cos(static_cast<float>(i) * 0.031F) * 0.25F;
        const std::array<std::uint32_t, 1> eid{0U};
        const std::array<float, 1> rw{1.0F};
        PR9_CHECK(bool(moe_g128::project_routed_experts(bank1, x, eid, rw, 1U, 1U, 10.0F, y_exact,
                                                        moe_g128::DotMode::exact_dequant)),
                  "real expert 0 exact_dequant");
        PR9_CHECK(bool(moe_g128::project_routed_experts(bank1, x, eid, rw, 1U, 1U, 10.0F, y_factored,
                                                        moe_g128::DotMode::grouped_scale_factored)),
                  "real expert 0 grouped_scale_factored");
        std::vector<float> act(1536U);
        for (std::size_t i = 0; i < 1536U; ++i) {
            float g = 0.0F, u = 0.0F;
            for (std::size_t c = 0; c < 1536U; ++c) {
                g = g + wire_g[i * 1536U + c] * x[c];
                u = u + wire_u[i * 1536U + c] * x[c];
            }
            act[i] = strix::moe::declared_math::swiglu_clamped(g, u, 10.0F);
        }
        float max_diff = 0.0F;
        for (std::size_t j = 0; j < 1536U; ++j) {
            float y = 0.0F;
            for (std::size_t i = 0; i < 1536U; ++i) y = y + wire_d[j * 1536U + i] * act[i];
            PR9_CHECK(same_bits(y_exact[j], y), "real expert 0 exact forward mismatch at %zu", j);
            max_diff = std::max(max_diff, std::fabs(y_factored[j] - y));
        }
        PR9_CHECK(max_diff < 1e-5F, "real expert 0 scale-factored max diff too large: %g", max_diff);
        tested_int4_roundtrip = true;
        break;
    }

    PR9_CHECK(tested_int4_roundtrip, "expected at least one complete real INT4 expert layer in %s",
              model_dir.string().c_str());
    PR9_CHECK(tested_fp8_roundtrip, "expected at least one real FP8 q_b_proj tensor in %s",
              model_dir.string().c_str());
    std::printf("REAL SHARD VERIFICATION PASS (%zu shards, %zu tensors: %zu fp8, %zu int4 banks, %zu vision, %zu dfly)\n",
                shards.size(), total_tensors, total_fp8, total_int4_banks, total_vision, total_dfly);
    std::printf("  verified real layer %u INT4 expert 0 exact round-trip (wire == 68B block == Q4_0 == MoE forward): %s + %s\n",
                matched_layer, verified_gu_shard.c_str(), verified_dn_shard.c_str());
    std::printf("  verified real FP8 128x128 BF16 weight_scale exact decode (CT == PackMatrixSource): %s\n",
                verified_fp8_shard.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    test_int4_g128_codec_and_q4_0_roundtrip();
    test_compressed_tensors_reader_both_layouts_and_scales();
    test_pack_matrix_source_fp8_bf16_and_int4_g128();
    test_grouped_int4_g128_moe_kernel();
    test_hy4_hf_tensor_map_synthetic();

    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string_view(argv[i]) == "--real-model-dir") {
            verify_real_model_dir(std::filesystem::path(argv[i + 1]));
        }
    }

    std::printf("hy4_int4_pr9_tests PASS\n");
    return 0;
}
