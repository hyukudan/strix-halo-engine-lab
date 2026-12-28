#include "strix/weight/compressed_tensors.hpp"
#include "strix/weight/source.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace w = strix::weight;

namespace {

#define CT_CHECK(c, ...)                                                               \
    do {                                                                               \
        if (!(c)) {                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                  \
            std::fprintf(stderr, __VA_ARGS__);                                         \
            std::fprintf(stderr, "\n");                                                \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

const char* kHy41FlashInt4Config = R"json({
  "model_type": "hy_v4_flash",
  "quantization_config": {
    "quant_method": "compressed-tensors",
    "format": "mixed-precision",
    "quantization_status": "compressed",
    "global_compression_ratio": null,
    "kv_cache_scheme": null,
    "config_groups": {
      "linear_fp8": {
        "weights": {
          "num_bits": 8,
          "type": "float",
          "strategy": "block",
          "block_structure": [128, 128],
          "symmetric": true,
          "dynamic": false,
          "observer": "minmax"
        },
        "input_activations": {
          "num_bits": 8,
          "type": "float",
          "strategy": "group",
          "group_size": 128,
          "symmetric": true,
          "dynamic": true,
          "observer": null
        },
        "output_activations": null,
        "targets": [
          "re:.*model\\.layers\\.\\d+\\.self_attn\\.(?:linear_gate|o_proj|q_b_proj)$"
        ],
        "format": "float-quantized"
      },
      "moe_int4": {
        "weights": {
          "num_bits": 4,
          "type": "int",
          "strategy": "group",
          "group_size": 128,
          "symmetric": true,
          "dynamic": false
        },
        "input_activations": {
          "num_bits": 8,
          "type": "float",
          "strategy": "token",
          "symmetric": true,
          "dynamic": true
        },
        "output_activations": null,
        "targets": [
          "re:.*model\\.layers\\.\\d+\\.mlp\\.experts\\.\\d+\\.(?:down_proj|gate_proj|up_proj)$"
        ],
        "format": "pack-quantized"
      },
      "draft_fp8_block_dfly": {
        "weights": {
          "num_bits": 8,
          "type": "float",
          "strategy": "block",
          "block_structure": [128, 128],
          "symmetric": true,
          "dynamic": false
        },
        "input_activations": {
          "num_bits": 8,
          "type": "float",
          "strategy": "tensor",
          "symmetric": true,
          "dynamic": true
        },
        "output_activations": null,
        "format": "float-quantized",
        "targets": [
          "re:.*model\\.dfly_layers\\.\\d+\\.mlp\\.down_proj$",
          "re:.*model\\.dfly_layers\\.\\d+\\.mlp\\.gate_proj$",
          "re:.*model\\.dfly_layers\\.\\d+\\.mlp\\.up_proj$",
          "re:.*model\\.dfly_layers\\.\\d+\\.self_attn\\.linear_gate$",
          "re:.*model\\.dfly_layers\\.\\d+\\.self_attn\\.o_proj$",
          "re:.*model\\.dfly_layers\\.\\d+\\.self_attn\\.q_b_proj$"
        ],
        "dfly_private_lm_head": {
          "weights": {
            "num_bits": 8,
            "type": "float",
            "strategy": "block",
            "block_structure": [128, 128],
            "symmetric": true,
            "dynamic": false,
            "observer": "minmax"
          },
          "input_activations": {
            "num_bits": 8,
            "type": "float",
            "strategy": "group",
            "symmetric": true,
            "dynamic": true,
            "group_size": 128,
            "observer": null
          },
          "output_activations": null,
          "format": "float-quantized",
          "targets": [
            "re:.*model\\.dfly_layers\\.lm_head$"
          ]
        },
        "dfly_lc_proj": {
          "weights": {
            "num_bits": 4,
            "type": "int",
            "strategy": "group",
            "group_size": 128,
            "symmetric": true,
            "dynamic": false
          },
          "input_activations": {
            "num_bits": 8,
            "type": "float",
            "strategy": "token",
            "symmetric": true,
            "dynamic": true
          },
          "output_activations": null,
          "format": "pack-quantized",
          "targets": [
            "re:.*model\\.dfly_layers\\.logit_correction\\.gate_proj$",
            "re:.*model\\.dfly_layers\\.logit_correction\\.up_proj$",
            "re:.*model\\.dfly_layers\\.logit_correction\\.down_proj$",
            "re:.*model\\.dfly_layers\\.logit_correction\\.out_proj$"
          ]
        }
      }
    },
    "ignore": [
      "re:^(?:language_model\\.)?lm_head$",
      "re:.*shared_head\\.head$",
      "re:^visual\\..*",
      "re:^vit\\..*",
      "re:.*model\\.layers\\.(?:0|42)\\.self_attn\\.(?:linear_gate|o_proj|q_b_proj)$",
      "re:.*model\\.layers\\.42\\.mlp\\.experts\\.\\d+\\.(?:down_proj|gate_proj|up_proj)$",
      "re:.*model\\.dfly_layers\\.\\d+\\.self_attn\\.kv_a_proj_with_mqa$",
      "re:.*model\\.dfly_layers\\.\\d+\\.self_attn\\.kv_b_proj$",
      "re:.*model\\.dfly_layers\\.\\d+\\.self_attn\\.q_a_proj$",
      "re:.*model\\.dfly_layers\\.confidence_head\\.proj$",
      "re:.*model\\.dfly_layers\\.mtp_fusion\\.eh_proj$"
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
        CT_CHECK(elem_bytes > 0, "unknown dtype %s", t.dtype.c_str());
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
            CT_CHECK(t.payload.size() == nbytes, "payload size mismatch for %s", t.name.c_str());
            body.insert(body.end(), t.payload.begin(), t.payload.end());
        } else {
            body.insert(body.end(), static_cast<std::size_t>(nbytes), w::Byte{0});
        }
    }
    header += "}";

    std::vector<w::Byte> file(8 + header.size() + body.size(), w::Byte{0});
    const std::uint64_t hlen = header.size();
    for (unsigned i = 0; i < 8; ++i) file[i] = w::Byte(static_cast<std::uint8_t>(hlen >> (8U * i)));
    std::memcpy(file.data() + 8, header.data(), header.size());
    if (!body.empty()) std::memcpy(file.data() + 8 + header.size(), body.data(), body.size());
    return file;
}

std::vector<w::Byte> i64_pair_bytes(std::int64_t a, std::int64_t b) {
    std::vector<w::Byte> out(16);
    std::memcpy(out.data(), &a, 8);
    std::memcpy(out.data() + 8, &b, 8);
    return out;
}

w::TensorIndex index_synthetic(const std::vector<SyntheticTensor>& tensors) {
    const auto bytes = build_safetensors(tensors);
    w::TensorIndex idx;
    const auto st = w::index_safetensors(w::memory_source(bytes), idx);
    CT_CHECK(bool(st), "index_safetensors failed: %s", st.detail.c_str());
    return idx;
}

void test_hy41_config_parsing_and_classification(const w::CompressedTensorsConfig& cfg) {
    CT_CHECK(cfg.quant_method == "compressed-tensors", "quant_method");
    CT_CHECK(cfg.format == "mixed-precision", "format");
    CT_CHECK(cfg.quantization_status == "compressed", "status");
    CT_CHECK(cfg.groups.size() == 5U, "expected 5 groups (3 top-level + 2 nested dfly), got %zu", cfg.groups.size());
    CT_CHECK(cfg.ignore.size() == 11U, "expected 11 ignore patterns, got %zu", cfg.ignore.size());

    // MoE INT4 g128 pack-quantized
    {
        const auto m = w::classify_compressed_module(cfg, "language_model.model.layers.1.mlp.experts.0.gate_proj");
        CT_CHECK(m.scheme == w::CompressedQuantScheme::int4_g128_pack_quantized && !m.ignored && m.group_name == "moe_int4",
                 "layer 1 expert gate_proj should be moe_int4");
    }
    // Attention FP8 128x128
    {
        const auto m = w::classify_compressed_module(cfg, "language_model.model.layers.5.self_attn.q_b_proj");
        CT_CHECK(m.scheme == w::CompressedQuantScheme::fp8_b128x128_block && !m.ignored && m.group_name == "linear_fp8",
                 "layer 5 self_attn.q_b_proj should be linear_fp8");
    }
    // Ignored layer 0 attention, layer 42 MTP, lm_head, visual/vit
    for (const char* name : {
             "language_model.model.layers.0.self_attn.q_b_proj",
             "language_model.model.layers.42.self_attn.o_proj",
             "language_model.model.layers.42.mlp.experts.3.down_proj",
             "lm_head",
             "language_model.lm_head",
             "visual.patch_embed.proj",
             "vit.blocks.0.mlp.fc1",
             "language_model.model.dfly_layers.0.self_attn.kv_a_proj_with_mqa",
             "language_model.model.dfly_layers.confidence_head.proj",
             "language_model.model.dfly_layers.mtp_fusion.eh_proj",
         }) {
        const auto m = w::classify_compressed_module(cfg, name);
        CT_CHECK(m.scheme == w::CompressedQuantScheme::unquantized && m.ignored,
                 "%s should be ignored/unquantized", name);
    }
    // Unmatched unquantized modules (Engram, L0 dense MLP, router)
    for (const char* name : {
             "language_model.model.layers.2.engram_kv",
             "language_model.model.layers.0.mlp.gate_proj",
             "language_model.model.layers.1.mlp.gate",
         }) {
        const auto m = w::classify_compressed_module(cfg, name);
        CT_CHECK(m.scheme == w::CompressedQuantScheme::unquantized && !m.ignored,
                 "%s should be unquantized (unmatched)", name);
    }
    // DFly2 FP8 layers + nested dfly_private_lm_head + nested dfly_lc_proj INT4
    {
        const auto m = w::classify_compressed_module(cfg, "language_model.model.dfly_layers.2.mlp.up_proj");
        CT_CHECK(m.scheme == w::CompressedQuantScheme::fp8_b128x128_block && m.group_name == "draft_fp8_block_dfly",
                 "dfly mlp.up_proj should be draft_fp8_block_dfly");
    }
    {
        const auto m = w::classify_compressed_module(cfg, "language_model.model.dfly_layers.lm_head");
        CT_CHECK(m.scheme == w::CompressedQuantScheme::fp8_b128x128_block &&
                     m.group_name == "draft_fp8_block_dfly.dfly_private_lm_head",
                 "dfly lm_head should be draft_fp8_block_dfly.dfly_private_lm_head");
    }
    {
        const auto m = w::classify_compressed_module(cfg, "language_model.model.dfly_layers.logit_correction.out_proj");
        CT_CHECK(m.scheme == w::CompressedQuantScheme::int4_g128_pack_quantized &&
                     m.group_name == "draft_fp8_block_dfly.dfly_lc_proj",
                 "dfly logit_correction.out_proj should be draft_fp8_block_dfly.dfly_lc_proj");
    }
}

void test_synthetic_tensor_validation(const w::CompressedTensorsConfig& cfg) {
    // 1. Valid INT4 g128 pack-quantized MoE expert + FP8 128x128 attention + BF16 ignored L0 attention
    const std::string moe = "language_model.model.layers.1.mlp.experts.0.gate_proj";
    const std::string attn = "language_model.model.layers.5.self_attn.o_proj";
    const std::string dfly_lc = "language_model.model.dfly_layers.logit_correction.gate_proj";
    const std::string l0_attn = "language_model.model.layers.0.self_attn.o_proj";

    const auto idx = index_synthetic({
        {moe + ".weight_packed", "I32", {64, 32}, {}},      // logical [64, 256]
        {moe + ".weight_scale", "BF16", {64, 2}, {}},       // 256 / 128 = 2
        {moe + ".weight_shape", "I64", {2}, i64_pair_bytes(64, 256)},
        {attn + ".weight", "F8_E4M3", {256, 384}, {}},
        {attn + ".weight_scale", "F32", {2, 3}, {}},        // ceil(256/128)=2, ceil(384/128)=3
        {dfly_lc + ".weight_packed", "I32", {128, 16}, {}}, // logical [128, 128]
        {dfly_lc + ".weight_scale", "F32", {128, 1}, {}},
        {dfly_lc + ".weight_shape", "I64", {2}, i64_pair_bytes(128, 128)},
        {l0_attn + ".weight", "BF16", {128, 128}, {}},
    });

    w::CompressedModuleValidation val_moe, val_attn, val_l0;
    CT_CHECK(bool(w::validate_compressed_module_tensors(cfg, idx, moe, 64, 256, &val_moe)), "valid moe int4");
    CT_CHECK(val_moe.scheme == w::CompressedQuantScheme::int4_g128_pack_quantized &&
                 val_moe.scale_kind == w::CompressedScaleKind::weight_scale &&
                 val_moe.scale_tensor_name == moe + ".weight_scale",
             "moe int4 validation metadata");
    CT_CHECK(bool(w::validate_compressed_module_tensors(cfg, idx, attn, 256, 384, &val_attn)), "valid attn fp8");
    CT_CHECK(val_attn.scheme == w::CompressedQuantScheme::fp8_b128x128_block &&
                 val_attn.scale_kind == w::CompressedScaleKind::weight_scale &&
                 val_attn.scale_tensor_name == attn + ".weight_scale",
             "attn fp8 direct weight_scale metadata");
    CT_CHECK(bool(w::validate_compressed_module_tensors(cfg, idx, dfly_lc, 128, 128)), "valid dfly lc int4");
    CT_CHECK(bool(w::validate_compressed_module_tensors(cfg, idx, l0_attn, 128, 128, &val_l0)), "valid l0 bf16");
    CT_CHECK(val_l0.scheme == w::CompressedQuantScheme::unquantized &&
                 val_l0.scale_kind == w::CompressedScaleKind::none && val_l0.scale_tensor_name.empty(),
             "unquantized validation metadata");

    // FP8 non-multiple-of-128 dims with weight_scale_inv
    const auto idx_inv = index_synthetic({
        {attn + ".weight", "F8_E4M3FN", {130, 260}, {}},
        {attn + ".weight_scale_inv", "F32", {2, 3}, {}},
    });
    w::CompressedModuleValidation val_inv;
    CT_CHECK(bool(w::validate_compressed_module_tensors(cfg, idx_inv, attn, 130, 260, &val_inv)),
             "valid fp8 scale_inv ceil");
    CT_CHECK(val_inv.scheme == w::CompressedQuantScheme::fp8_b128x128_block &&
                 val_inv.scale_kind == w::CompressedScaleKind::weight_scale_inv &&
                 val_inv.scale_tensor_name == attn + ".weight_scale_inv",
             "attn fp8 weight_scale_inv metadata");

    // Reject ambiguous FP8 module carrying both weight_scale and weight_scale_inv
    const auto bad_fp8_both = index_synthetic({
        {attn + ".weight", "F8_E4M3", {256, 384}, {}},
        {attn + ".weight_scale", "F32", {2, 3}, {}},
        {attn + ".weight_scale_inv", "F32", {2, 3}, {}},
    });
    const auto both_st = w::validate_compressed_module_tensors(cfg, bad_fp8_both, attn, 256, 384);
    CT_CHECK(!bool(both_st) && both_st.code == w::Error::malformed,
             "must reject ambiguous weight_scale + weight_scale_inv");

    // Reject wrong weight_shape payload
    const auto bad_shape = index_synthetic({
        {moe + ".weight_packed", "I32", {64, 32}, {}},
        {moe + ".weight_scale", "BF16", {64, 2}, {}},
        {moe + ".weight_shape", "I64", {2}, i64_pair_bytes(64, 512)},
    });
    CT_CHECK(!bool(w::validate_compressed_module_tensors(cfg, bad_shape, moe, 64, 256)),
             "must reject mismatched weight_shape payload");

    // Reject weight_zero_point on symmetric INT4
    const auto bad_zp = index_synthetic({
        {moe + ".weight_packed", "I32", {64, 32}, {}},
        {moe + ".weight_scale", "BF16", {64, 2}, {}},
        {moe + ".weight_shape", "I64", {2}, i64_pair_bytes(64, 256)},
        {moe + ".weight_zero_point", "I32", {64, 1}, {}},
    });
    CT_CHECK(!bool(w::validate_compressed_module_tensors(cfg, bad_zp, moe, 64, 256)),
             "must reject weight_zero_point on symmetric INT4");

    // Reject weight_g_idx (activation ordering) on INT4
    const auto bad_gidx = index_synthetic({
        {moe + ".weight_packed", "I32", {64, 32}, {}},
        {moe + ".weight_scale", "BF16", {64, 2}, {}},
        {moe + ".weight_shape", "I64", {2}, i64_pair_bytes(64, 256)},
        {moe + ".weight_g_idx", "I32", {256}, {}},
    });
    const auto gidx_st = w::validate_compressed_module_tensors(cfg, bad_gidx, moe, 64, 256);
    CT_CHECK(!bool(gidx_st) && gidx_st.code == w::Error::unsupported_arithmetic,
             "must reject weight_g_idx with unsupported_arithmetic");

    // Reject wrong FP8 scale grid
    const auto bad_fp8_scale = index_synthetic({
        {attn + ".weight", "F8_E4M3", {256, 384}, {}},
        {attn + ".weight_scale", "F32", {2, 2}, {}},
    });
    CT_CHECK(!bool(w::validate_compressed_module_tensors(cfg, bad_fp8_scale, attn, 256, 384)),
             "must reject wrong FP8 scale grid");

    // Reject quantized dtype on ignored BF16 module
    const auto bad_ignored = index_synthetic({
        {l0_attn + ".weight", "F8_E4M3", {128, 128}, {}},
    });
    CT_CHECK(!bool(w::validate_compressed_module_tensors(cfg, bad_ignored, l0_attn, 128, 128)),
             "must reject F8_E4M3 on ignored BF16 module");
}

void test_unpack_int4_g128() {
    // 256 columns = 32 int32 words, 2 groups of 128
    std::vector<std::int32_t> packed(32, 0);
    // Pack nibbles [0, 1, 8, 15, 7, 9, 2, 14] -> signed [-8, -7, 0, +7, -1, +1, -6, +6]
    const std::uint32_t word0 = 0U | (1U << 4) | (8U << 8) | (15U << 12) |
                                (7U << 16) | (9U << 20) | (2U << 24) | (14U << 28);
    packed[0] = static_cast<std::int32_t>(word0);
    packed[16] = static_cast<std::int32_t>(word0);  // first word of group 1 (col 128..135)

    const std::array<float, 2> scales{0.25F, 2.0F};
    std::vector<float> out(256, 0.0F);
    CT_CHECK(bool(w::unpack_int4_g128_row(packed, scales, out)), "unpack_int4_g128_row failed");

    const std::array<int, 8> expected_q{-8, -7, 0, 7, -1, 1, -6, 6};
    for (std::size_t i = 0; i < 8; ++i) {
        CT_CHECK(std::fabs(out[i] - static_cast<float>(expected_q[i]) * 0.25F) < 1e-6F, "group 0 mismatch at %zu", i);
        CT_CHECK(std::fabs(out[128 + i] - static_cast<float>(expected_q[i]) * 2.0F) < 1e-6F,
                 "group 1 mismatch at %zu", i);
    }

    // Reject non-multiple-of-128 output
    std::vector<float> bad_out(64, 0.0F);
    CT_CHECK(!bool(w::unpack_int4_g128_row(packed, scales, bad_out)), "must reject width 64");
}

void test_error_rejections() {
    const std::vector<std::pair<const char*, const char*>> bad_cases = {
        {"unsupported quant_method", R"({"quant_method":"awq","config_groups":{}})"},
        {"unsupported quantization_status",
         R"({"quant_method":"compressed-tensors","quantization_status":"initialized","config_groups":{"g":{"format":"pack-quantized","weights":{"num_bits":4,"type":"int","strategy":"group","group_size":128,"symmetric":true,"dynamic":false},"targets":["re:.*"]}}})"},
        {"non-null kv_cache_scheme",
         R"({"quant_method":"compressed-tensors","kv_cache_scheme":{"num_bits":8},"config_groups":{"g":{"format":"pack-quantized","weights":{"num_bits":4,"type":"int","strategy":"group","group_size":128,"symmetric":true,"dynamic":false},"targets":["re:.*"]}}})"},
        {"asymmetric int4",
         R"({"quant_method":"compressed-tensors","config_groups":{"g":{"format":"pack-quantized","weights":{"num_bits":4,"type":"int","strategy":"group","group_size":128,"symmetric":false,"dynamic":false},"targets":["re:.*"]}}})"},
        {"unsupported int4 group_size 64",
         R"({"quant_method":"compressed-tensors","config_groups":{"g":{"format":"pack-quantized","weights":{"num_bits":4,"type":"int","strategy":"group","group_size":64,"symmetric":true,"dynamic":false},"targets":["re:.*"]}}})"},
        {"unsupported fp8 block_structure 64x64",
         R"({"quant_method":"compressed-tensors","config_groups":{"g":{"format":"float-quantized","weights":{"num_bits":8,"type":"float","strategy":"block","block_structure":[64,64],"symmetric":true,"dynamic":false},"targets":["re:.*"]}}})"},
        {"unsupported num_bits 2",
         R"({"quant_method":"compressed-tensors","config_groups":{"g":{"format":"pack-quantized","weights":{"num_bits":2,"type":"int","strategy":"group","group_size":128,"symmetric":true,"dynamic":false},"targets":["re:.*"]}}})"},
        {"non-null output_activations",
         R"({"quant_method":"compressed-tensors","config_groups":{"g":{"format":"pack-quantized","weights":{"num_bits":4,"type":"int","strategy":"group","group_size":128,"symmetric":true,"dynamic":false},"output_activations":{"num_bits":8,"type":"float","strategy":"tensor"},"targets":["re:.*"]}}})"},
        {"invalid target regex",
         R"({"quant_method":"compressed-tensors","config_groups":{"g":{"format":"pack-quantized","weights":{"num_bits":4,"type":"int","strategy":"group","group_size":128,"symmetric":true,"dynamic":false},"targets":["re:[unclosed"]}}})"},
        {"unsupported actorder group",
         R"({"quant_method":"compressed-tensors","config_groups":{"g":{"format":"pack-quantized","weights":{"num_bits":4,"type":"int","strategy":"group","group_size":128,"symmetric":true,"dynamic":false,"actorder":"group"},"targets":["re:.*"]}}})"},
        {"unsupported actorder dynamic",
         R"({"quant_method":"compressed-tensors","config_groups":{"g":{"format":"pack-quantized","weights":{"num_bits":4,"type":"int","strategy":"group","group_size":128,"symmetric":true,"dynamic":false,"actorder":"dynamic"},"targets":["re:.*"]}}})"},
        {"unsupported actorder true",
         R"({"quant_method":"compressed-tensors","config_groups":{"g":{"format":"pack-quantized","weights":{"num_bits":4,"type":"int","strategy":"group","group_size":128,"symmetric":true,"dynamic":false,"actorder":true},"targets":["re:.*"]}}})"},
        {"malformed actorder integer",
         R"({"quant_method":"compressed-tensors","config_groups":{"g":{"format":"pack-quantized","weights":{"num_bits":4,"type":"int","strategy":"group","group_size":128,"symmetric":true,"dynamic":false,"actorder":1},"targets":["re:.*"]}}})"},
        {"unsupported top-level actorder",
         R"({"quant_method":"compressed-tensors","actorder":"group","config_groups":{"g":{"format":"pack-quantized","weights":{"num_bits":4,"type":"int","strategy":"group","group_size":128,"symmetric":true,"dynamic":false},"targets":["re:.*"]}}})"},
    };

    for (const auto& [label, json] : bad_cases) {
        w::CompressedTensorsConfig out;
        const auto st = w::parse_compressed_tensors_config(json, out);
        CT_CHECK(!bool(st), "expected rejection for %s", label);
    }

    // Disabled and layout-preserving actorder spellings (null, false, "none", "static", "weight") are accepted.
    for (const char* actorder_val : {"null", "false", R"("none")", R"("static")", R"("weight")"}) {
        const std::string json =
            std::string(R"({"quant_method":"compressed-tensors","config_groups":{"g":{"format":"pack-quantized","weights":{"num_bits":4,"type":"int","strategy":"group","group_size":128,"symmetric":true,"dynamic":false,"actorder":)") +
            actorder_val + R"(},"targets":["re:.*\\.gate_proj$"]}}})";
        w::CompressedTensorsConfig out;
        const auto st = w::parse_compressed_tensors_config(json, out);
        CT_CHECK(bool(st), "expected acceptance for actorder=%s: %s", actorder_val, st.detail.c_str());
        CT_CHECK(out.compiled_patterns != nullptr, "expected compiled_patterns cache populated");
        const auto m = w::classify_compressed_module(out, "model.layers.0.mlp.gate_proj");
        CT_CHECK(m.scheme == w::CompressedQuantScheme::int4_g128_pack_quantized, "cached regex match");
        // Verify mutation safety if a caller modifies ignore after parsing.
        out.ignore.push_back("re:.*\\.gate_proj$");
        const auto m_ignored = w::classify_compressed_module(out, "model.layers.0.mlp.gate_proj");
        CT_CHECK(m_ignored.ignored && m_ignored.scheme == w::CompressedQuantScheme::unquantized,
                 "fallback regex match after mutation");
    }

    // re: targets and ignore rules anchor at the start (match_continuous), so mid-name matches are rejected.
    {
        const char* json = R"json({
          "quant_method": "compressed-tensors",
          "config_groups": {
            "g": {
              "format": "pack-quantized",
              "weights": {"num_bits": 4, "type": "int", "strategy": "group", "group_size": 128, "symmetric": true, "dynamic": false},
              "targets": ["re:model\\.layers\\.\\d+\\.mlp\\.gate_proj$"]
            }
          }
        })json";
        w::CompressedTensorsConfig anchored_cfg;
        const auto st = w::parse_compressed_tensors_config(json, anchored_cfg);
        CT_CHECK(bool(st), "anchored regex config parse failed: %s", st.detail.c_str());

        const auto head_match = w::classify_compressed_module(anchored_cfg, "model.layers.0.mlp.gate_proj");
        CT_CHECK(head_match.scheme == w::CompressedQuantScheme::int4_g128_pack_quantized,
                 "anchored re: target must match from start");

        const auto mid_match = w::classify_compressed_module(anchored_cfg, "prefix.model.layers.0.mlp.gate_proj");
        CT_CHECK(mid_match.scheme == w::CompressedQuantScheme::unquantized,
                 "anchored re: target must not match mid-name (cached path)");

        // Exercise uncached fallback path with a mutated ignore pattern as well.
        anchored_cfg.ignore.push_back("re:layers\\.0\\.mlp\\.gate_proj$");
        const auto mid_ignore = w::classify_compressed_module(anchored_cfg, "model.layers.0.mlp.gate_proj");
        CT_CHECK(!mid_ignore.ignored && mid_ignore.scheme == w::CompressedQuantScheme::int4_g128_pack_quantized,
                 "anchored re: ignore must not match mid-name (fallback path)");

        anchored_cfg.ignore.push_back("re:model\\.layers\\.0\\.mlp\\.gate_proj$");
        const auto start_ignore = w::classify_compressed_module(anchored_cfg, "model.layers.0.mlp.gate_proj");
        CT_CHECK(start_ignore.ignored && start_ignore.scheme == w::CompressedQuantScheme::unquantized,
                 "anchored re: ignore must match from start (fallback path)");
    }
}

}  // namespace

int main(int argc, char** argv) {
    w::CompressedTensorsConfig cfg;
    const auto st = w::parse_compressed_tensors_config(kHy41FlashInt4Config, cfg);
    CT_CHECK(bool(st), "parse_compressed_tensors_config failed: %s", st.detail.c_str());

    test_hy41_config_parsing_and_classification(cfg);
    test_synthetic_tensor_validation(cfg);
    test_unpack_int4_g128();
    test_error_rejections();

    if (argc > 1) {
        std::ifstream ifs(argv[1], std::ios::binary);
        CT_CHECK(ifs.good(), "failed to open %s", argv[1]);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        w::CompressedTensorsConfig real_cfg;
        const auto rst = w::parse_compressed_tensors_config(ss.str(), real_cfg);
        CT_CHECK(bool(rst), "real config parse failed: %s", rst.detail.c_str());
        test_hy41_config_parsing_and_classification(real_cfg);
        std::printf("real config %s: %zu groups, %zu ignore rules verified\n",
                    argv[1], real_cfg.groups.size(), real_cfg.ignore.size());
    }

    std::printf("compressed_tensors_tests PASS\n");
    return 0;
}
