#pragma once

#include "strix/weight/admission.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::weight {

enum class CompressedQuantScheme : std::uint8_t {
    unquantized = 0,
    int4_g128_pack_quantized,
    fp8_b128x128_block,
};

struct CompressedQuantArgs {
    std::uint32_t num_bits = 0;
    std::string type;      // "int" or "float"
    std::string strategy;  // "group", "block", "token", "tensor", "channel"
    std::uint32_t group_size = 0;
    std::array<std::uint32_t, 2> block_structure{0, 0};
    bool symmetric = false;
    bool dynamic = false;
};

struct CompressedConfigGroup {
    std::string name;
    std::string format;  // "pack-quantized" or "float-quantized"
    CompressedQuantArgs weights;
    bool has_input_activations = false;
    CompressedQuantArgs input_activations;
    std::vector<std::string> targets;
    CompressedQuantScheme scheme = CompressedQuantScheme::unquantized;
};

struct CompressedTensorsConfig {
    struct CompiledPatterns;

    std::string quant_method;
    std::string format;
    std::string quantization_status;
    std::vector<CompressedConfigGroup> groups;
    std::vector<std::string> ignore;
    // Precompiled regex cache populated by parse_compressed_tensors_config().
    std::shared_ptr<const CompiledPatterns> compiled_patterns;
};

struct CompressedModuleMatch {
    CompressedQuantScheme scheme = CompressedQuantScheme::unquantized;
    std::string group_name;
    bool ignored = false;
};

// Parses a HuggingFace config.json (reading top-level "quantization_config") or a standalone
// quantization_config JSON object using the compressed-tensors format.
// Recognizes INT4 group-128 symmetric pack-quantized and FP8 128x128 symmetric block float-quantized
// groups (including nested sub-groups such as Hy4.1-flash-INT4's draft_fp8_block_dfly.*).
// Rejects unsupported bitwidths, strategies, block/group sizes, asymmetric weights, or invalid regexes.
Status parse_compressed_tensors_config(std::string_view config_json, CompressedTensorsConfig& out);

// Classifies a module name (without ".weight" / ".weight_packed" suffix) against ignore patterns
// first, then config_groups in declaration order.
CompressedModuleMatch classify_compressed_module(const CompressedTensorsConfig& config,
                                                 std::string_view module_name);

enum class CompressedScaleKind : std::uint8_t {
    none = 0,
    weight_scale,      // dequant multiplier stored as *.weight_scale
    weight_scale_inv,  // dequant multiplier stored as *.weight_scale_inv (FP8 block-scale naming; multiply, do not divide)
};

struct CompressedModuleValidation {
    CompressedQuantScheme scheme = CompressedQuantScheme::unquantized;
    CompressedScaleKind scale_kind = CompressedScaleKind::none;
    std::string scale_tensor_name;
};

// Validates that a safetensors TensorIndex carries the exact companion tensors, dtypes, and shapes
// required for `module_name` under `config` at logical shape [expected_rows, expected_cols].
// When `out` is non-null, records the resolved scheme and whether `.weight_scale` or `.weight_scale_inv`
// was found (ambiguous presence of both is rejected as malformed).
Status validate_compressed_module_tensors(const CompressedTensorsConfig& config,
                                          const TensorIndex& index,
                                          std::string_view module_name,
                                          std::uint64_t expected_rows,
                                          std::uint64_t expected_cols,
                                          CompressedModuleValidation* out = nullptr);

// Unpacks one row of symmetric INT4 group-128 pack-quantized weights (8 nibbles per int32,
// signed value = nibble - 8) and applies per-128-column scales.
Status unpack_int4_g128_row(std::span<const std::int32_t> packed_row,
                            std::span<const float> scale_row,
                            std::span<float> out);

}  // namespace strix::weight
