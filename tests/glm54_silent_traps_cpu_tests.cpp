// Focused CPU unit tests for GLM-5.4 silent-trap fixes while preserving GLM-5.3 behavior.
#include "glm/load/glm_hybrid_rot_lut.hpp"
#include "glm/load/glm_model_facts.hpp"
#include "moe_core/int4_layer_policy.hpp"
#include "strix/glm_pair_profile_table.hpp"

#include <array>
#include <cstdio>
#include <string>

namespace {
int checks = 0, failures = 0;
#define CHECK(c)                                                                       \
    do {                                                                               \
        ++checks;                                                                      \
        if (!(c)) {                                                                    \
            ++failures;                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);          \
        }                                                                              \
    } while (0)
}  // namespace

int main() {
    // 1. int4_layer_policy: ordinals 0, 62, 63, 64, 74 are independent with no aliasing.
    {
        namespace mc = strix::moe_core;
        constexpr unsigned kOrds[] = {0U, 62U, 63U, 64U, 74U};
        for (unsigned target : kOrds) {
            mc::Int4LayerPolicy p;
            p.set_source_mask(mc::parse_int4_source_layers_128(std::to_string(target), "L"));
            for (unsigned probe : kOrds) CHECK(p.int4(probe) == (probe != target));
            CHECK(p.count(75U) == 74U);
        }
        mc::Int4LayerPolicy all_five;
        all_five.set_source_mask(mc::parse_int4_source_layers_128("0,62,63,64,74", "L"));
        for (unsigned probe : kOrds) CHECK(!all_five.int4(probe));
        CHECK(all_five.int4(1U) && all_five.int4(61U) && all_five.int4(65U) && all_five.int4(73U) && all_five.int4(75U));
        CHECK(all_five.count(75U) == 70U);
        // Legacy 64-bit GLM-5.3 policy unchanged.
        mc::Int4LayerPolicy legacy;
        legacy.source_mask = mc::parse_int4_source_layers("0-24", "L");
        CHECK(legacy.source_mask == 0x1ffffffULL && legacy.source_mask_hi == 0ULL && legacy.count(42U) == 17U);
    }

    // 2. glm_pair_profile_table: model_id isolation prevents GLM-5.4 from inheriting GLM-5.3 receipts.
    {
        namespace rd = strix::glm::rank_defaults;
        const auto link = rd::kMeasuredPrefillLayouts[0];
        CHECK(rd::prefill_settings(link, true) == rd::kTurboPrefillSettings);
        CHECK(rd::prefill_settings(link, false) == rd::kFullScratchPrefillSettings);
        CHECK(rd::prefill_settings(link, true, true, "") == rd::kTurboPrefillSettings);
        CHECK(rd::prefill_settings(link, true, true, "glm-5.3-flash") == rd::kTurboPrefillSettings);
        CHECK(rd::prefill_settings(link, true, false, "glm-5.3-flash") == rd::kTurboPlainPrefillSettings);
        const auto glm54_key = rd::prefill_settings(link, true, true, "glm-5.4");
        CHECK(glm54_key != rd::kTurboPrefillSettings);
        CHECK(glm54_key.find("glm-5.4-") == 0U);
        CHECK(rd::prefill_settings(link, true, false, "glm-5.4") != rd::kTurboPlainPrefillSettings);
        CHECK(rd::profile_model_matches(""));
        CHECK(rd::profile_model_matches("glm-5.3-flash"));
        CHECK(rd::profile_model_matches("glm-5.3-flash", "glm-5.3-flash"));
        CHECK(!rd::profile_model_matches("glm-5.4"));
        CHECK(!rd::profile_model_matches("glm-5.4", "glm-5.3-flash"));
        CHECK(!rd::profile_model_matches("glm-5.4", ""));
        CHECK(rd::profile_model_matches("glm-5.4", "glm-5.4"));
    }

    // 3. glm_model_facts & glm_hybrid_rot_lut: explicit mtp_layer_id=78 treats layer 45 as trunk and 78 as MTP.
    {
        namespace rd = strix::glm::rank_defaults;
        namespace hy = strix::weight::hybrid_rot_lut;
        namespace ghy = strix::glm::hybrid_rot_lut;

        // Default (GLM-5.3) stays on layer 45.
        const auto names45 = rd::mtp_tensor_names();
        CHECK(!names45.empty() && names45.front().starts_with("model.language_model.layers.45."));
        const auto names78 = rd::mtp_tensor_names(78U);
        CHECK(names78.size() == names45.size());
        CHECK(names78.front().starts_with("model.language_model.layers.78."));
        for (const auto& n : names78) CHECK(n.find(".layers.45.") == std::string::npos);

        const std::string_view dense45 = "model.language_model.layers.45.self_attn.q_a_proj.weight";
        const std::string_view shared45 = "model.language_model.layers.45.mlp.shared_experts.gate_proj.weight";
        const std::string_view dense78 = "model.language_model.layers.78.self_attn.q_a_proj.weight";
        const std::string_view shared78 = "model.language_model.layers.78.mlp.shared_experts.gate_proj.weight";

        // Default classify() preserves GLM-5.3 behavior: layer 45 is drafter, layer 78 is trunk.
        CHECK(ghy::classify(dense45).role == hy::Role::drafter);
        CHECK(ghy::classify(shared45).role == hy::Role::drafter);
        CHECK(ghy::classify(dense78).role == hy::Role::dense);
        CHECK(ghy::classify(shared78).role == hy::Role::shared_expert);

        // Explicit mtp_layer_id=78 (GLM-5.4): layer 45 is trunk, layer 78 is drafter.
        CHECK(ghy::classify(dense45, 78U).role == hy::Role::dense);
        CHECK(ghy::classify(shared45, 78U).role == hy::Role::shared_expert);
        CHECK(ghy::classify(dense78, 78U).role == hy::Role::drafter);
        CHECK(ghy::classify(shared78, 78U).role == hy::Role::drafter);
    }

    std::printf("glm54 silent traps cpu tests: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
