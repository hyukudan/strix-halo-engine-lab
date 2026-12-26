#include "strix/glm/glm_loop_config.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_failures;
    }
}

std::string json_array(std::size_t n, auto&& fn) {
    std::ostringstream oss;
    oss << "[";
    for (std::size_t i = 0; i < n; ++i) {
        if (i) oss << ",";
        oss << "\"" << fn(i) << "\"";
    }
    oss << "]";
    return oss.str();
}

// Inline representative fixture matching the real zai-org/GLM-5.4 config.json schema.
std::string make_valid_glm54_json(
    std::uint32_t prelude = 26,
    std::uint32_t loop_layers = 28,
    std::uint32_t coda = 24,
    std::uint32_t cycles = 2,
    std::uint32_t num_layers = 78,
    std::uint32_t qk_head_dim = 256,
    std::uint32_t first_k_dense = 3,
    const std::string& model_type = "glm_loop",
    const std::string& indexer_override = "") {
    const std::string indexer_types = indexer_override.empty()
        ? json_array(num_layers, [](std::size_t i) {
              return (i < 3 || (i >= 2 && (i - 2) % 4 == 0)) ? "full" : "shared";
          })
        : indexer_override;
    const std::string layer_types = json_array(num_layers, [](std::size_t) { return "indexed_attention"; });
    const std::string mlp_types = json_array(num_layers, [first_k_dense](std::size_t i) {
        return i < first_k_dense ? "dense" : "sparse";
    });

    std::ostringstream oss;
    oss << R"({
  "architectures": ["GlmLoopForConditionalGeneration"],
  "eos_token_id": [154820, 154827, 154829],
  "image_start_token_id": 154830,
  "image_end_token_id": 154831,
  "image_token_id": 154854,
  "video_start_token_id": 154832,
  "video_end_token_id": 154833,
  "video_token_id": 154855,
  "model_type": ")" << model_type << R"(",
  "tie_word_embeddings": false,
  "transformers_version": "5.28.0",
  "text_config": {
    "model_type": "glm_loop_text",
    "dtype": "bfloat16",
    "hidden_act": "silu",
    "attention_bias": false,
    "attention_dropout": 0.0,
    "eos_token_id": [154820, 154827, 154829],
    "pad_token_id": 154820,
    "vocab_size": 154880,
    "max_position_embeddings": 1048576,
    "num_hidden_layers": )" << num_layers << R"(,
    "hidden_size": 6144,
    "intermediate_size": 12288,
    "first_k_dense_replace": )" << first_k_dense << R"(,
    "num_nextn_predict_layers": 1,
    "rms_norm_eps": 1e-5,
    "loop_prelude_layers": )" << prelude << R"(,
    "loop_layers": )" << loop_layers << R"(,
    "loop_coda_layers": )" << coda << R"(,
    "loop_cycles": )" << cycles << R"(,
    "loop_swa_window": 128,
    "num_attention_heads": 64,
    "num_key_value_heads": 64,
    "q_lora_rank": 2048,
    "kv_lora_rank": 512,
    "qk_head_dim": )" << qk_head_dim << R"(,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "v_head_dim": 256,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 2048,
    "indexer_rope_interleave": true,
    "index_share_for_mtp_iteration": true,
    "indexer_types": )" << indexer_types << R"(,
    "layer_types": )" << layer_types << R"(,
    "mlp_layer_types": )" << mlp_types << R"(,
    "moe_intermediate_size": 2048,
    "moe_router_dtype": "float32",
    "n_group": 1,
    "topk_group": 1,
    "n_routed_experts": 256,
    "n_shared_experts": 1,
    "num_experts_per_tok": 8,
    "norm_topk_prob": true,
    "routed_scaling_factor": 2.5,
    "scoring_func": "sigmoid",
    "topk_method": "noaux_tc",
    "rope_interleave": true,
    "rope_parameters": {
      "mrope_section": [8, 12, 12],
      "partial_rotary_factor": 1.0,
      "rope_theta": 8000000,
      "rope_type": "default"
    },
    "tie_word_embeddings": false
  },
  "vision_config": {
    "model_type": "glm_loop_vision",
    "attention_bias": true,
    "attention_dropout": 0.0,
    "depth": 24,
    "hidden_act": "silu",
    "hidden_size": 1024,
    "image_size": 448,
    "in_channels": 3,
    "initializer_range": 0.02,
    "intermediate_size": 4096,
    "num_heads": 16,
    "out_hidden_size": 6144,
    "patch_size": 14,
    "projection_intermediate_size": 10240,
    "rms_norm_eps": 1e-5,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2
  },
  "quantization_config": {
    "quant_method": "mxfp8",
    "fmt": "e4m3",
    "scale_fmt": "ue8m0",
    "activation_scheme": "dynamic",
    "weight_block_size": [1, 32],
    "modules_to_not_convert": ["lm_head", "model.language_model.loop_damp_gates.0"]
  }
})";
    return oss.str();
}

void test_valid_config() {
    using namespace strix::glm::loop;
    const GlmLoopConfig cfg = load_glm_loop_config(make_valid_glm54_json());

    check(cfg.model_type == "glm_loop", "model_type == glm_loop");
    check(cfg.image_start_token_id == 154830 && cfg.image_end_token_id == 154831 && cfg.image_token_id == 154854,
          "image token IDs parsed");
    check(cfg.video_start_token_id == 154832 && cfg.video_end_token_id == 154833 && cfg.video_token_id == 154855,
          "video token IDs parsed");
    check(cfg.text.num_hidden_layers == 78, "num_hidden_layers == 78");
    check(cfg.text.hidden_size == 6144, "hidden_size == 6144");
    check(cfg.text.loop_start() == 26 && cfg.text.loop_end() == 54, "loop range [26, 54)");
    check(cfg.text.loop_cycles == 2 && cfg.text.loop_swa_window == 128, "loop cycles/swa");
    check(cfg.text.effective_layers() == 106, "effective_layers == 106");

    const auto plan = cfg.text.loop_plan(strix::core::LoopKv::per_pass);
    check(plan.valid() && plan.looped() && plan.visits() == 106 && plan.kv == strix::core::LoopKv::per_pass,
          "shared LoopPlan (per_pass) matches 106 visits");
    const auto shared_plan = cfg.text.loop_plan(strix::core::LoopKv::shared_first);
    check(shared_plan.valid() && shared_plan.looped() && shared_plan.visits() == 106 &&
              shared_plan.kv == strix::core::LoopKv::shared_first && shared_plan.state_slots() == 78,
          "shared LoopPlan (shared_first) uses 78 state slots");

    check(cfg.text.has_mtp() && cfg.text.mtp_layer_id() == 78, "MTP layer id == 78");
    check(cfg.text.count_indexer_type("full") == 21, "21 full indexer layers");
    check(cfg.text.count_indexer_type("shared") == 57, "57 shared indexer layers");
    check(cfg.text.count_mlp_layer_type("dense") == 3, "3 dense layers");
    check(cfg.text.count_mlp_layer_type("sparse") == 75, "75 sparse MoE layers");
    check(cfg.text.n_routed_experts == 256 && cfg.text.num_experts_per_tok == 8, "MoE expert counts");
    check(cfg.text.rope.mrope_section.size() == 3 && cfg.text.rope.rope_theta == 8000000.0, "MRoPE config");

    check(cfg.vision.present && cfg.vision.depth == 24 && cfg.vision.out_hidden_size == 6144, "vision config");
    check(cfg.quantization.present && cfg.quantization.quant_method == "mxfp8", "quant config");
    check(cfg.quantization.modules_to_not_convert_count() == 2, "modules_to_not_convert count");
    check(cfg.quantization.modules_to_not_convert.size() == 2 &&
              cfg.quantization.modules_to_not_convert[0] == "lm_head" &&
              cfg.quantization.modules_to_not_convert[1] == "model.language_model.loop_damp_gates.0",
          "modules_to_not_convert names preserved");
}

void test_defaults_and_null_sections() {
    using namespace strix::glm::loop;

    // 1. Omitted rope_interleave and indexer_rope_interleave default to true.
    {
        std::string j = make_valid_glm54_json();
        const auto erase_line = [&j](const std::string& needle) {
            const auto pos = j.find(needle);
            check(pos != std::string::npos, "fixture contains " + needle);
            if (pos != std::string::npos) j.erase(pos, needle.size());
        };
        erase_line("\"indexer_rope_interleave\": true,\n");
        erase_line("\"rope_interleave\": true,\n");
        const GlmLoopConfig cfg = load_glm_loop_config(j);
        check(cfg.text.indexer_rope_interleave, "omitted indexer_rope_interleave defaults to true");
        check(cfg.text.rope_interleave, "omitted rope_interleave defaults to true");
    }

    // 2. null vision_config and null quantization_config treated as absent.
    {
        std::string j = make_valid_glm54_json();
        const auto vc = j.find("\"vision_config\": {");
        check(vc != std::string::npos, "fixture contains vision_config");
        if (vc != std::string::npos) {
            j.resize(vc);
            j += "\"vision_config\": null, \"quantization_config\": null}";
        }
        const GlmLoopConfig cfg = load_glm_loop_config(j);
        check(!cfg.vision.present, "null vision_config treated as absent");
        check(!cfg.quantization.present, "null quantization_config treated as absent");
    }
}

void test_optional_golden_config() {
    using namespace strix::glm::loop;
    const char* golden_path =
        R"(C:\Users\Usuario\.agyai-home\.gemini\antigravity-cli\brain\410ea211-ed42-45de-bbd8-b652218d947b\scratch\glm54_config.json)";
    std::ifstream ifs(golden_path);
    if (!ifs) {
        std::cout << "glm_loop_config_tests: golden config not present, skipping\n";
        return;
    }
    const std::string json_text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const GlmLoopConfig cfg = load_glm_loop_config(json_text);
    check(cfg.text.num_hidden_layers == 78, "golden: num_hidden_layers == 78");
    check(cfg.text.effective_layers() == 106, "golden: effective_layers == 106");
    check(cfg.text.has_mtp() && cfg.text.mtp_layer_id() == 78, "golden: mtp_layer_id == 78");
    check(cfg.text.count_indexer_type("full") == 21, "golden: 21 full indexers");
    check(cfg.text.indexer_rope_interleave && cfg.text.rope_interleave, "golden: interleave RoPE true");
    check(cfg.quantization.present && cfg.quantization.modules_to_not_convert_count() == 893,
          "golden: 893 modules_to_not_convert");
}

void test_invalid_configs() {
    using namespace strix::glm::loop;

    // 1. Loop segment sum mismatch
    {
        const auto cfg = parse_glm_loop_config(make_valid_glm54_json(26, 28, 25, 2, 78));
        check(!validate_glm_loop_config(cfg).empty(), "rejects prelude+loop+coda != num_hidden_layers");
    }
    // 2. Zero loop cycles
    {
        const auto cfg = parse_glm_loop_config(make_valid_glm54_json(26, 28, 24, 0, 78));
        check(!validate_glm_loop_config(cfg).empty(), "rejects loop_cycles == 0");
    }
    // 3. Empty loop body with cycles > 1
    {
        const auto cfg = parse_glm_loop_config(make_valid_glm54_json(54, 0, 24, 2, 78));
        check(!validate_glm_loop_config(cfg).empty(), "rejects loop_layers == 0 with loop_cycles > 1");
    }
    // 4. Wrong model_type
    {
        const auto cfg = parse_glm_loop_config(make_valid_glm54_json(26, 28, 24, 2, 78, 256, 3, "glm4"));
        check(!validate_glm_loop_config(cfg).empty(), "rejects wrong model_type");
    }
    // 5. Mismatched qk_head_dim
    {
        const auto cfg = parse_glm_loop_config(make_valid_glm54_json(26, 28, 24, 2, 78, 192));
        check(!validate_glm_loop_config(cfg).empty(), "rejects qk_nope + qk_rope != qk_head_dim");
    }
    // 6. Invalid indexer_types length
    {
        const auto cfg = parse_glm_loop_config(make_valid_glm54_json(26, 28, 24, 2, 78, 256, 3, "glm_loop", R"(["full"])"));
        check(!validate_glm_loop_config(cfg).empty(), "rejects wrong indexer_types length");
    }
    // 7. Invalid indexer_types[0] == "shared"
    {
        const std::string bad_idx = json_array(78, [](std::size_t) { return "shared"; });
        const auto cfg = parse_glm_loop_config(make_valid_glm54_json(26, 28, 24, 2, 78, 256, 3, "glm_loop", bad_idx));
        check(!validate_glm_loop_config(cfg).empty(), "rejects indexer_types[0] == 'shared'");
    }
    // 8. Missing required field
    {
        bool threw = false;
        try {
            (void)parse_glm_loop_config(R"({"model_type":"glm_loop","architectures":["GlmLoopForConditionalGeneration"]})");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "throws on missing text_config");
    }
    // 9. Malformed JSON
    {
        bool threw = false;
        try {
            (void)parse_glm_loop_config("{not json");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "throws on malformed JSON");
    }
    // 10. Duplicate JSON key (parse_json_unique)
    {
        bool threw = false;
        try {
            (void)parse_glm_loop_config(
                R"({"model_type":"glm_loop","model_type":"glm_loop","architectures":["GlmLoopForConditionalGeneration"]})");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "throws on duplicate JSON key");
    }
    // 11. Non-integer uint32 field
    {
        std::string j = make_valid_glm54_json();
        const auto pos = j.find("\"loop_cycles\": 2");
        check(pos != std::string::npos, "fixture contains loop_cycles");
        if (pos != std::string::npos) j.replace(pos, 16, "\"loop_cycles\": 2.5");
        bool threw = false;
        try {
            (void)parse_glm_loop_config(j);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "throws on non-integer loop_cycles");
    }
    // 12. Missing rope_parameters
    {
        std::string j = make_valid_glm54_json();
        const auto pos = j.find("\"rope_parameters\"");
        check(pos != std::string::npos, "fixture contains rope_parameters");
        if (pos != std::string::npos) j.replace(pos, 17, "\"rope_params_gone\"");
        bool threw = false;
        try {
            (void)parse_glm_loop_config(j);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "throws on missing rope_parameters");
    }
    // 13. rope_theta == 0 rejected by validator
    {
        std::string j = make_valid_glm54_json();
        const auto pos = j.find("8000000");
        check(pos != std::string::npos, "fixture contains rope_theta");
        if (pos != std::string::npos) j.replace(pos, 7, "0");
        const auto cfg = parse_glm_loop_config(j);
        check(!validate_glm_loop_config(cfg).empty(), "rejects rope_theta == 0");
    }
    // 14. Empty mrope_section rejected by validator
    {
        std::string j = make_valid_glm54_json();
        const auto pos = j.find("[8, 12, 12]");
        check(pos != std::string::npos, "fixture contains mrope_section");
        if (pos != std::string::npos) j.replace(pos, 11, "[]");
        const auto cfg = parse_glm_loop_config(j);
        check(!validate_glm_loop_config(cfg).empty(), "rejects empty mrope_section");
    }
    // 15. Missing/zero loop_swa_window when loop_cycles > 1
    {
        std::string j = make_valid_glm54_json();
        const auto pos = j.find("\"loop_swa_window\": 128");
        check(pos != std::string::npos, "fixture contains loop_swa_window");
        if (pos != std::string::npos) j.replace(pos, 22, "\"loop_swa_window\": 0");
        const auto cfg = parse_glm_loop_config(j);
        check(!validate_glm_loop_config(cfg).empty(), "rejects loop_swa_window == 0 with loop_cycles > 1");
    }
    // 16. shared indexer at loop_start (layer 26)
    {
        const std::string bad_idx = json_array(78, [](std::size_t i) {
            if (i == 26) return "shared";
            return (i < 3 || (i >= 2 && (i - 2) % 4 == 0)) ? "full" : "shared";
        });
        const auto cfg = parse_glm_loop_config(make_valid_glm54_json(26, 28, 24, 2, 78, 256, 3, "glm_loop", bad_idx));
        check(!validate_glm_loop_config(cfg).empty(), "rejects shared indexer at layer 26");
    }
    // 17. shared indexer at loop_end (layer 54)
    {
        const std::string bad_idx = json_array(78, [](std::size_t i) {
            if (i == 54) return "shared";
            return (i < 3 || (i >= 2 && (i - 2) % 4 == 0)) ? "full" : "shared";
        });
        const auto cfg = parse_glm_loop_config(make_valid_glm54_json(26, 28, 24, 2, 78, 256, 3, "glm_loop", bad_idx));
        check(!validate_glm_loop_config(cfg).empty(), "rejects shared indexer at layer 54");
    }
    // 18. Invalid MXFP8 fmt
    {
        std::string j = make_valid_glm54_json();
        const auto pos = j.find("\"fmt\": \"e4m3\"");
        check(pos != std::string::npos, "fixture contains mxfp8 fmt");
        if (pos != std::string::npos) j.replace(pos, 13, "\"fmt\": \"e5m2\"");
        const auto cfg = parse_glm_loop_config(j);
        check(!validate_glm_loop_config(cfg).empty(), "rejects invalid MXFP8 fmt");
    }
    // 19. Invalid MXFP8 scale_fmt
    {
        std::string j = make_valid_glm54_json();
        const auto pos = j.find("\"scale_fmt\": \"ue8m0\"");
        check(pos != std::string::npos, "fixture contains mxfp8 scale_fmt");
        if (pos != std::string::npos) j.replace(pos, 20, "\"scale_fmt\": \"fp32\"");
        const auto cfg = parse_glm_loop_config(j);
        check(!validate_glm_loop_config(cfg).empty(), "rejects invalid MXFP8 scale_fmt");
    }
    // 20. Invalid MXFP8 weight_block_size
    {
        std::string j = make_valid_glm54_json();
        const auto pos = j.find("\"weight_block_size\": [1, 32]");
        check(pos != std::string::npos, "fixture contains weight_block_size");
        if (pos != std::string::npos) j.replace(pos, 28, "\"weight_block_size\": [1, 16]");
        const auto cfg = parse_glm_loop_config(j);
        check(!validate_glm_loop_config(cfg).empty(), "rejects invalid MXFP8 weight_block_size");
    }
    // 21. Empty vision_config.model_type rejected when vision_config is present
    {
        std::string j = make_valid_glm54_json();
        const auto pos = j.find("\"model_type\": \"glm_loop_vision\"");
        check(pos != std::string::npos, "fixture contains vision model_type");
        if (pos != std::string::npos) j.replace(pos, 31, "\"model_type\": \"\"");
        const auto cfg = parse_glm_loop_config(j);
        check(!validate_glm_loop_config(cfg).empty(), "rejects empty vision_config.model_type");
    }
    // 22. qk_nope_head_dim + qk_rope_head_dim uint32 overflow
    {
        auto cfg = parse_glm_loop_config(make_valid_glm54_json());
        cfg.text.qk_nope_head_dim = 0xFFFFFFC0u;
        cfg.text.qk_rope_head_dim = 64u;
        cfg.text.qk_head_dim = 0u;  // would match wrapped uint32 sum if not widened to uint64
        check(!validate_glm_loop_config(cfg).empty(), "rejects qk_nope + qk_rope uint32 overflow");
    }
    // 23. partial_rotary_factor out of (0, 1]
    {
        auto cfg = parse_glm_loop_config(make_valid_glm54_json());
        cfg.text.rope.partial_rotary_factor = 0.0;
        check(!validate_glm_loop_config(cfg).empty(), "rejects partial_rotary_factor == 0");
    }
    // 24. num_nextn_predict_layers > 1
    {
        auto cfg = parse_glm_loop_config(make_valid_glm54_json());
        cfg.text.num_nextn_predict_layers = 2;
        check(!validate_glm_loop_config(cfg).empty(), "rejects num_nextn_predict_layers > 1");
    }
}

}  // namespace

int main() {
    test_valid_config();
    test_defaults_and_null_sections();
    test_invalid_configs();
    test_optional_golden_config();
    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "glm_loop_config_tests: PASS\n";
    return EXIT_SUCCESS;
}
