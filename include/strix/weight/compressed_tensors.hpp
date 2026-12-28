#pragma once

#include "strix/weight/admission.hpp"
#include "strix/weight/formats/int4_g128.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::weight {

class PackCheckpoint;

enum class CompressedQuantScheme : std::uint8_t {
    unquantized = 0,
    int4_g128_pack_quantized,
    fp8_b128x128_block,
};

using CompressedScaleDtype = int4_g128::ScaleDtype;

enum class CompressedExpertLayout : std::uint8_t {
    none = 0,
    per_expert_2d,  // <experts_prefix>.{e}.{gate,up,down}_proj.weight_packed [rows, cols/8]
    fused_bank_3d,  // <experts_prefix>.{gate_up,down}_proj_packed [experts, rows, cols/8]
};

enum class CompressedExpertProjection : std::uint8_t {
    gate_proj = 0,
    up_proj,
    gate_up_proj,
    down_proj,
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

// Classifies an expert bank prefix (e.g. "model.layers.14.mlp.experts") for a projection
// (gate_proj, up_proj, gate_up_proj, or down_proj) against config_groups/ignore by evaluating the
// canonical per-expert module target(s) (e.g. "<prefix>.0.gate_proj" & "<prefix>.0.up_proj").
CompressedModuleMatch classify_compressed_expert_bank(const CompressedTensorsConfig& config,
                                                      std::string_view experts_prefix,
                                                      CompressedExpertProjection projection);

enum class CompressedScaleKind : std::uint8_t {
    none = 0,
    weight_scale,      // dequant multiplier stored as *.weight_scale or *_scale
    weight_scale_inv,  // dequant multiplier stored as *.weight_scale_inv or *_scale_inv (multiply, do not divide)
};

struct CompressedModuleValidation {
    CompressedQuantScheme scheme = CompressedQuantScheme::unquantized;
    CompressedScaleKind scale_kind = CompressedScaleKind::none;
    CompressedScaleDtype scale_dtype = CompressedScaleDtype::none;
    CompressedExpertLayout expert_layout = CompressedExpertLayout::none;
    std::string scale_tensor_name;
};

// Validates that a safetensors TensorIndex carries the exact companion tensors, dtypes, and shapes
// required for `module_name` under `config` at logical shape [expected_rows, expected_cols].
// When `out` is non-null, records the resolved scheme, scale dtype, and whether `.weight_scale` or
// `.weight_scale_inv` was found (ambiguous presence of both is rejected as malformed).
Status validate_compressed_module_tensors(const CompressedTensorsConfig& config,
                                          const TensorIndex& index,
                                          std::string_view module_name,
                                          std::uint64_t expected_rows,
                                          std::uint64_t expected_cols,
                                          CompressedModuleValidation* out = nullptr);

Status validate_compressed_module_tensors(const CompressedTensorsConfig& config,
                                          const PackCheckpoint& checkpoint,
                                          std::string_view module_name,
                                          std::uint64_t expected_rows,
                                          std::uint64_t expected_cols,
                                          CompressedModuleValidation* out = nullptr);

// Validates a MoE routed-expert bank at `experts_prefix` (e.g. "model.layers.14.mlp.experts") for
// `projection` at logical shape [expected_experts, expected_rows, expected_cols].
// Supports both:
//   - Fused rank-3 checkpoint banks: `<prefix>.gate_up_proj_packed` + `_scale` [E, 2*inter, hidden/8]
//     and `<prefix>.down_proj_packed` + `_scale` [E, hidden, inter/8] (real Hy4.1-flash-INT4 layout)
//   - Per-expert rank-2 modules: `<prefix>.{e}.{gate,up,down}_proj.weight_packed` + `.weight_scale` + `.weight_shape`
// Rejects ambiguous dual scales, zero points, weight_g_idx, and shape/dtype mismatches.
Status validate_compressed_expert_bank(const CompressedTensorsConfig& config,
                                       const TensorIndex& index,
                                       std::string_view experts_prefix,
                                       CompressedExpertProjection projection,
                                       std::uint64_t expected_experts,
                                       std::uint64_t expected_rows,
                                       std::uint64_t expected_cols,
                                       CompressedModuleValidation* out = nullptr);

Status validate_compressed_expert_bank(const CompressedTensorsConfig& config,
                                       const PackCheckpoint& checkpoint,
                                       std::string_view experts_prefix,
                                       CompressedExpertProjection projection,
                                       std::uint64_t expected_experts,
                                       std::uint64_t expected_rows,
                                       std::uint64_t expected_cols,
                                       CompressedModuleValidation* out = nullptr);

// Bound view of a compressed-tensors FP8 128x128 block-quantized matrix (F8_E4M3 codes + F32/BF16/F16 block scales).
struct CompressedFp8MatrixView {
    std::size_t rows = 0;
    std::size_t cols = 0;
    Slice codes;
    Slice scales;
    CompressedScaleKind scale_kind = CompressedScaleKind::none;
    CompressedScaleDtype scale_dtype = CompressedScaleDtype::none;
    std::string weight_name;
    std::string scale_name;
};

// Bound view of a single rank-2 INT4 group-128 pack-quantized matrix (I32 codes + F32/BF16/F16 group scales).
struct CompressedInt4MatrixView {
    std::size_t rows = 0;
    std::size_t cols = 0;
    Slice codes;
    Slice scales;
    CompressedScaleKind scale_kind = CompressedScaleKind::none;
    CompressedScaleDtype scale_dtype = CompressedScaleDtype::none;
    std::string packed_name;
    std::string scale_name;
    bool has_weight_shape = false;
};

// Bound view of a fused rank-3 INT4 group-128 expert bank:
//   codes:  I32 [experts, rows, cols / 8]
//   scales: BF16 / F16 / F32 [experts, rows, cols / 128]
// For gate_up_proj_packed (fused_gate_up = true), rows = 2 * inter: rows [0, inter) = gate, [inter, 2*inter) = up.
struct CompressedInt4ExpertBankView {
    std::size_t experts = 0;
    std::size_t rows = 0;
    std::size_t cols = 0;
    Slice codes;
    Slice scales;
    CompressedScaleKind scale_kind = CompressedScaleKind::none;
    CompressedScaleDtype scale_dtype = CompressedScaleDtype::none;
    std::string packed_name;
    std::string scale_name;
    bool fused_gate_up = false;

    // Extracts a zero-copy view of one expert's full [rows, cols] matrix.
    Status expert_slice(std::size_t expert, CompressedInt4MatrixView& out) const;
    // Extracts a zero-copy view of [first_row, first_row + row_count) of one expert (e.g. gate or up half).
    Status expert_row_window(std::size_t expert, std::size_t first_row, std::size_t row_count,
                             CompressedInt4MatrixView& out) const;
};

// Shared compressed-tensors binding helpers (overloaded for single-shard TensorIndex and multi-shard PackCheckpoint).
Status bind_compressed_fp8_matrix(const CompressedTensorsConfig& config,
                                  const TensorIndex& index,
                                  std::string_view module_name,
                                  std::uint64_t expected_rows,
                                  std::uint64_t expected_cols,
                                  CompressedFp8MatrixView& out);

Status bind_compressed_fp8_matrix(const CompressedTensorsConfig& config,
                                  const PackCheckpoint& checkpoint,
                                  std::string_view module_name,
                                  std::uint64_t expected_rows,
                                  std::uint64_t expected_cols,
                                  CompressedFp8MatrixView& out);

Status bind_compressed_int4_matrix(const CompressedTensorsConfig& config,
                                   const TensorIndex& index,
                                   std::string_view module_name,
                                   std::uint64_t expected_rows,
                                   std::uint64_t expected_cols,
                                   CompressedInt4MatrixView& out);

Status bind_compressed_int4_matrix(const CompressedTensorsConfig& config,
                                   const PackCheckpoint& checkpoint,
                                   std::string_view module_name,
                                   std::uint64_t expected_rows,
                                   std::uint64_t expected_cols,
                                   CompressedInt4MatrixView& out);

Status bind_compressed_int4_expert_bank(const CompressedTensorsConfig& config,
                                        const TensorIndex& index,
                                        std::string_view experts_prefix,
                                        CompressedExpertProjection projection,
                                        std::uint64_t expected_experts,
                                        std::uint64_t expected_rows,
                                        std::uint64_t expected_cols,
                                        CompressedInt4ExpertBankView& out);

Status bind_compressed_int4_expert_bank(const CompressedTensorsConfig& config,
                                        const PackCheckpoint& checkpoint,
                                        std::string_view experts_prefix,
                                        CompressedExpertProjection projection,
                                        std::uint64_t expected_experts,
                                        std::uint64_t expected_rows,
                                        std::uint64_t expected_cols,
                                        CompressedInt4ExpertBankView& out);

// Decodes a bound FP8 128x128 block-quantized matrix (F32, BF16, or F16 scales) into dense row-major FP32 [rows, cols].
// Rejects NaN E4M3 codes and non-finite scales.
Status decode_compressed_fp8_matrix(const CompressedFp8MatrixView& view, std::vector<float>& out);

// Decodes a bound INT4 g128 pack-quantized matrix (F32, BF16, or F16 scales) into dense row-major FP32 [rows, cols].
// Rejects non-finite scales.
Status decode_compressed_int4_matrix(const CompressedInt4MatrixView& view, std::vector<float>& out);

// Decodes one row [0, view.rows) of a bound INT4 g128 matrix into FP32 [view.cols].
Status decode_compressed_int4_row(const CompressedInt4MatrixView& view, std::size_t row, std::span<float> out);

// Unpacks one row of symmetric INT4 group-128 pack-quantized weights (8 nibbles per int32,
// signed value = nibble - 8) and applies per-128-column scales.
Status unpack_int4_g128_row(std::span<const std::int32_t> packed_row,
                            std::span<const float> scale_row,
                            std::span<float> out);

}  // namespace strix::weight
