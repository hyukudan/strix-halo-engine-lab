#include "strix/weight/compressed_tensors.hpp"

#include "strix/serve/json.hpp"
#include "strix/weight/formats/fp8_block.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include "strix/weight/pack_source.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::weight {

struct CompiledPatternEntry {
    std::string raw;
    std::optional<std::regex> regex;
};

struct CompressedTensorsConfig::CompiledPatterns {
    std::vector<CompiledPatternEntry> ignore;
    std::vector<std::vector<CompiledPatternEntry>> group_targets;
};

namespace {

constexpr std::size_t kMaxConfigBytes = 1024U * 1024U;
constexpr std::size_t kMaxConfigValues = 65536U;
constexpr std::uint64_t kInt4PackFactor = int4_g128::kPackFactor;
constexpr std::uint64_t kInt4GroupSize = int4_g128::kGroupSize;
constexpr std::uint64_t kFp8BlockSize = 128U;

struct CompressedLookup {
    const TensorIndex* index = nullptr;
    const PackCheckpoint* checkpoint = nullptr;

    [[nodiscard]] const RawTensor* find(std::string_view name) const {
        if (checkpoint != nullptr) return checkpoint->find(name);
        if (index != nullptr) {
            for (const auto& t : index->tensors) {
                if (t.name == name) return &t;
            }
        }
        return nullptr;
    }
};

bool is_reserved_group_key(std::string_view key) {
    return key == "weights" || key == "input_activations" || key == "output_activations" ||
           key == "targets" || key == "format";
}

Status parse_u32(const serve::Json& j, std::string_view ctx, std::uint32_t& out) {
    if (!j.is_number()) return {Error::malformed, std::string(ctx) + ": expected integer"};
    try {
        const auto v = j.as_int();
        if (v < 0 || v > 0x7FFFFFFFLL) return {Error::malformed, std::string(ctx) + ": integer out of range"};
        out = static_cast<std::uint32_t>(v);
        return {Error::ok, {}};
    } catch (const std::exception& e) {
        return {Error::malformed, std::string(ctx) + ": " + e.what()};
    }
}

Status validate_no_actorder(const serve::Json* field, std::string_view ctx) {
    if (!field || field->is_null()) return {Error::ok, {}};
    if (field->is_bool()) {
        if (!field->as_bool()) return {Error::ok, {}};
        return {Error::unsupported_arithmetic, std::string(ctx) + ": activation ordering (actorder) is unsupported"};
    }
    if (field->is_string()) {
        const auto& v = field->as_string();
        // "static" (default GPTQ value in llm-compressor) and "weight" affect calibration order only and
        // preserve the standard checkpoint layout without weight_g_idx remapping; reject "group", "dynamic",
        // and any other layout-altering ordering.
        if (v.empty() || v == "none" || v == "static" || v == "weight") return {Error::ok, {}};
        return {Error::unsupported_arithmetic,
                std::string(ctx) + ": unsupported activation ordering actorder='" + v + "'"};
    }
    return {Error::malformed, std::string(ctx) + ": expected null, boolean, or string"};
}

Status parse_quant_args(const serve::Json& obj, std::string_view ctx, CompressedQuantArgs& out) {
    if (!obj.is_object()) return {Error::malformed, std::string(ctx) + ": expected object"};
    out = CompressedQuantArgs{};

    const auto* bits = obj.find("num_bits");
    if (!bits) return {Error::malformed, std::string(ctx) + ": missing num_bits"};
    if (auto s = parse_u32(*bits, std::string(ctx) + ".num_bits", out.num_bits); !s) return s;

    const auto* type = obj.find("type");
    if (!type || !type->is_string()) return {Error::malformed, std::string(ctx) + ": missing string type"};
    out.type = type->as_string();

    const auto* strategy = obj.find("strategy");
    if (!strategy || !strategy->is_string()) return {Error::malformed, std::string(ctx) + ": missing string strategy"};
    out.strategy = strategy->as_string();

    if (const auto* gs = obj.find("group_size"); gs && !gs->is_null()) {
        if (auto s = parse_u32(*gs, std::string(ctx) + ".group_size", out.group_size); !s) return s;
    }

    if (const auto* bs = obj.find("block_structure"); bs && !bs->is_null()) {
        if (!bs->is_array() || bs->as_array().size() != 2U)
            return {Error::malformed, std::string(ctx) + ".block_structure: expected [rows, cols]"};
        if (auto s = parse_u32(bs->as_array()[0], std::string(ctx) + ".block_structure[0]", out.block_structure[0]); !s)
            return s;
        if (auto s = parse_u32(bs->as_array()[1], std::string(ctx) + ".block_structure[1]", out.block_structure[1]); !s)
            return s;
    }

    if (const auto* sym = obj.find("symmetric"); sym && !sym->is_null()) {
        if (!sym->is_bool()) return {Error::malformed, std::string(ctx) + ".symmetric: expected boolean"};
        out.symmetric = sym->as_bool();
    }
    if (const auto* dyn = obj.find("dynamic"); dyn && !dyn->is_null()) {
        if (!dyn->is_bool()) return {Error::malformed, std::string(ctx) + ".dynamic: expected boolean"};
        out.dynamic = dyn->as_bool();
    }
    if (auto s = validate_no_actorder(obj.find("actorder"), std::string(ctx) + ".actorder"); !s) return s;
    return {Error::ok, {}};
}

Status compile_pattern(std::string_view pattern, std::string_view ctx, CompiledPatternEntry& out) {
    if (pattern.empty()) return {Error::malformed, std::string(ctx) + ": empty target/ignore pattern"};
    out.raw = std::string(pattern);
    out.regex.reset();
    if (pattern.starts_with("re:")) {
        try {
            out.regex.emplace(std::string(pattern.substr(3)), std::regex::ECMAScript);
        } catch (const std::regex_error& e) {
            return {Error::malformed, std::string(ctx) + ": invalid regex '" + std::string(pattern) + "': " + e.what()};
        }
    }
    return {Error::ok, {}};
}

Status classify_group_scheme(const CompressedConfigGroup& group, CompressedQuantScheme& out) {
    const auto& w = group.weights;
    if (w.dynamic) {
        return {Error::unsupported_arithmetic,
                "compressed-tensors group '" + group.name + "': dynamic weights are unsupported"};
    }
    if (!w.symmetric) {
        return {Error::unsupported_arithmetic,
                "compressed-tensors group '" + group.name + "': asymmetric weights are unsupported"};
    }
    if (group.format == "pack-quantized") {
        if (w.type == "int" && w.num_bits == 4U && w.strategy == "group" && w.group_size == kInt4GroupSize) {
            out = CompressedQuantScheme::int4_g128_pack_quantized;
            return {Error::ok, {}};
        }
        return {Error::unsupported_arithmetic,
                "compressed-tensors group '" + group.name +
                    "': unsupported pack-quantized scheme (only INT4 group_size=128 symmetric is supported)"};
    }
    if (group.format == "float-quantized") {
        if (w.type == "float" && w.num_bits == 8U && w.strategy == "block" &&
            w.block_structure[0] == kFp8BlockSize && w.block_structure[1] == kFp8BlockSize) {
            out = CompressedQuantScheme::fp8_b128x128_block;
            return {Error::ok, {}};
        }
        return {Error::unsupported_arithmetic,
                "compressed-tensors group '" + group.name +
                    "': unsupported float-quantized scheme (only FP8 block_structure=[128,128] symmetric is supported)"};
    }
    return {Error::unknown_format,
            "compressed-tensors group '" + group.name + "': unsupported format '" + group.format + "'"};
}

Status parse_group_recursive(const std::string& name,
                             const serve::Json& obj,
                             std::string_view default_format,
                             std::vector<CompressedConfigGroup>& out,
                             std::vector<std::vector<CompiledPatternEntry>>& compiled_targets) {
    if (!obj.is_object()) return {Error::malformed, "config_groups." + name + ": expected object"};

    if (auto s = validate_no_actorder(obj.find("actorder"), "config_groups." + name + ".actorder"); !s) return s;

    CompressedConfigGroup group;
    group.name = name;

    if (const auto* fmt = obj.find("format"); fmt && !fmt->is_null()) {
        if (!fmt->is_string()) return {Error::malformed, "config_groups." + name + ".format: expected string"};
        group.format = fmt->as_string();
    } else if (!default_format.empty() && default_format != "mixed-precision") {
        group.format = std::string(default_format);
    } else {
        return {Error::malformed, "config_groups." + name + ": missing format"};
    }

    const auto* weights = obj.find("weights");
    if (!weights || weights->is_null())
        return {Error::malformed, "config_groups." + name + ": missing weights"};
    if (auto s = parse_quant_args(*weights, "config_groups." + name + ".weights", group.weights); !s) return s;

    if (const auto* in_act = obj.find("input_activations"); in_act && !in_act->is_null()) {
        group.has_input_activations = true;
        if (auto s = parse_quant_args(*in_act, "config_groups." + name + ".input_activations", group.input_activations);
            !s) {
            return s;
        }
    }
    if (const auto* out_act = obj.find("output_activations"); out_act && !out_act->is_null()) {
        return {Error::unsupported_arithmetic,
                "config_groups." + name + ": output_activations quantization is unsupported"};
    }

    const auto* targets = obj.find("targets");
    if (!targets || !targets->is_array() || targets->as_array().empty())
        return {Error::malformed, "config_groups." + name + ": targets must be a non-empty string array"};
    std::vector<CompiledPatternEntry> group_compiled;
    group_compiled.reserve(targets->as_array().size());
    for (const auto& entry : targets->as_array()) {
        if (!entry.is_string())
            return {Error::malformed, "config_groups." + name + ".targets: expected string"};
        CompiledPatternEntry compiled;
        if (auto s = compile_pattern(entry.as_string(), "config_groups." + name + ".targets", compiled); !s) return s;
        group.targets.push_back(entry.as_string());
        group_compiled.push_back(std::move(compiled));
    }

    if (auto s = classify_group_scheme(group, group.scheme); !s) return s;
    out.push_back(std::move(group));
    compiled_targets.push_back(std::move(group_compiled));

    // Some real checkpoints (including tencent/Hy4.1-flash-INT4) nest sub-groups inside a parent group
    // object (e.g. draft_fp8_block_dfly.dfly_private_lm_head and draft_fp8_block_dfly.dfly_lc_proj).
    for (const auto& [key, val] : obj.as_object()) {
        if (is_reserved_group_key(key)) continue;
        if (val.is_object() && val.find("weights") != nullptr) {
            if (auto s = parse_group_recursive(name + "." + key, val, default_format, out, compiled_targets); !s)
                return s;
        }
    }
    return {Error::ok, {}};
}

bool pattern_matches(std::string_view pattern,
                     const CompiledPatternEntry* cached,
                     std::string_view module_name) {
    if (pattern.starts_with("re:")) {
        if (cached && cached->raw == pattern && cached->regex.has_value()) {
            return std::regex_search(module_name.begin(), module_name.end(), *cached->regex,
                                     std::regex_constants::match_continuous);
        }
        const std::regex re(std::string(pattern.substr(3)), std::regex::ECMAScript);
        return std::regex_search(module_name.begin(), module_name.end(), re,
                                 std::regex_constants::match_continuous);
    }
    return pattern == module_name;
}

CompressedScaleDtype parse_float_scale_dtype(std::string_view dtype) noexcept {
    if (dtype == "F32") return CompressedScaleDtype::f32;
    if (dtype == "BF16") return CompressedScaleDtype::bf16;
    if (dtype == "F16") return CompressedScaleDtype::f16;
    return CompressedScaleDtype::none;
}

bool is_float_scale_dtype(std::string_view dtype) noexcept {
    return parse_float_scale_dtype(dtype) != CompressedScaleDtype::none;
}

bool is_fp8_e4m3_dtype(std::string_view dtype) noexcept {
    return dtype == "F8_E4M3" || dtype == "F8_E4M3FN";
}

bool has_rank2_shape(const RawTensor& t, std::uint64_t r, std::uint64_t c) noexcept {
    return !t.opaque() && t.shape.rank == 2U && t.shape.dims[0] == r && t.shape.dims[1] == c;
}

bool has_rank3_shape(const RawTensor& t, std::uint64_t d0, std::uint64_t d1, std::uint64_t d2) noexcept {
    return !t.opaque() && t.shape.rank == 3U && t.shape.dims[0] == d0 && t.shape.dims[1] == d1 &&
           t.shape.dims[2] == d2;
}

std::string_view expert_projection_stem(CompressedExpertProjection projection) noexcept {
    switch (projection) {
    case CompressedExpertProjection::gate_proj: return "gate_proj";
    case CompressedExpertProjection::up_proj: return "up_proj";
    case CompressedExpertProjection::gate_up_proj: return "gate_up_proj";
    case CompressedExpertProjection::down_proj: return "down_proj";
    }
    return {};
}

// Resolves direct vs `_inv` companion scale tensor names, rejecting simultaneous presence as ambiguous.
Status resolve_scale_pair(const CompressedLookup& lookup,
                          std::string_view ctx,
                          const std::string& direct_name,
                          const std::string& inv_name,
                          const RawTensor*& scale_out,
                          CompressedScaleKind& kind_out,
                          std::string& name_out) {
    const auto* direct = lookup.find(direct_name);
    const auto* inv = lookup.find(inv_name);
    if (direct && inv) {
        return {Error::malformed,
                std::string(ctx) + ": ambiguous scale tensors (both " + direct_name + " and " + inv_name + " present)"};
    }
    if (direct) {
        scale_out = direct;
        kind_out = CompressedScaleKind::weight_scale;
        name_out = direct_name;
        return {Error::ok, {}};
    }
    if (inv) {
        scale_out = inv;
        kind_out = CompressedScaleKind::weight_scale_inv;
        name_out = inv_name;
        return {Error::ok, {}};
    }
    scale_out = nullptr;
    kind_out = CompressedScaleKind::none;
    name_out.clear();
    return {Error::malformed, std::string(ctx) + ": missing scale tensor (" + direct_name + " or " + inv_name + ")"};
}

Status validate_module_impl(const CompressedTensorsConfig& config,
                            const CompressedLookup& lookup,
                            std::string_view module_name,
                            std::uint64_t expected_rows,
                            std::uint64_t expected_cols,
                            CompressedModuleValidation* out,
                            CompressedFp8MatrixView* fp8_view,
                            CompressedInt4MatrixView* int4_view) {
    if (out != nullptr) *out = {};
    if (fp8_view != nullptr) *fp8_view = {};
    if (int4_view != nullptr) *int4_view = {};
    if (expected_rows == 0U || expected_cols == 0U)
        return {Error::unsupported_shape, "compressed-tensors: empty expected matrix shape"};

    const auto match = classify_compressed_module(config, module_name);
    const std::string prefix(module_name);

    if (lookup.find(prefix + ".weight_g_idx") != nullptr) {
        return {Error::unsupported_arithmetic,
                prefix + ": weight_g_idx (activation ordering) is unsupported"};
    }

    if (match.scheme == CompressedQuantScheme::int4_g128_pack_quantized) {
        if (expected_cols % kInt4GroupSize != 0U) {
            return {Error::unsupported_shape,
                    prefix + ": INT4 group-128 requires columns divisible by 128"};
        }
        const auto* packed = lookup.find(prefix + ".weight_packed");
        const auto* shape = lookup.find(prefix + ".weight_shape");
        if (lookup.find(prefix + ".weight_zero_point") != nullptr) {
            return {Error::unsupported_arithmetic,
                    prefix + ": symmetric INT4 pack-quantized forbids weight_zero_point"};
        }
        if (!packed || packed->wire_dtype != "I32" ||
            !has_rank2_shape(*packed, expected_rows, expected_cols / kInt4PackFactor)) {
            return {Error::malformed,
                    prefix + ": missing or malformed I32 weight_packed [rows, cols/8]"};
        }
        const RawTensor* scale = nullptr;
        CompressedScaleKind scale_kind = CompressedScaleKind::none;
        std::string scale_name;
        if (auto s = resolve_scale_pair(lookup, prefix, prefix + ".weight_scale", prefix + ".weight_scale_inv",
                                        scale, scale_kind, scale_name);
            !s) {
            return s;
        }
        const auto scale_dtype = parse_float_scale_dtype(scale->wire_dtype);
        if (scale_dtype == CompressedScaleDtype::none ||
            !has_rank2_shape(*scale, expected_rows, expected_cols / kInt4GroupSize)) {
            return {Error::malformed,
                    prefix + ": missing or malformed " + scale_name + " [rows, cols/128]"};
        }
        if (!shape || shape->wire_dtype != "I64" || shape->opaque() || shape->shape.rank != 1U ||
            shape->shape.dims[0] != 2U || shape->payload.range.bytes != 16U) {
            return {Error::malformed, prefix + ": missing or malformed I64[2] weight_shape"};
        }
        if (shape->payload.source) {
            std::array<Byte, 16> raw{};
            if (auto s = read_slice(shape->payload, raw); !s) return s;
            std::int64_t dims[2]{};
            std::memcpy(dims, raw.data(), sizeof(dims));
            if (dims[0] < 0 || dims[1] < 0 || static_cast<std::uint64_t>(dims[0]) != expected_rows ||
                static_cast<std::uint64_t>(dims[1]) != expected_cols) {
                return {Error::malformed, prefix + ": weight_shape values disagree with expected shape"};
            }
        }
        if (out != nullptr) {
            out->scheme = match.scheme;
            out->scale_kind = scale_kind;
            out->scale_dtype = scale_dtype;
            out->expert_layout = CompressedExpertLayout::per_expert_2d;
            out->scale_tensor_name = scale_name;
        }
        if (int4_view != nullptr) {
            int4_view->rows = static_cast<std::size_t>(expected_rows);
            int4_view->cols = static_cast<std::size_t>(expected_cols);
            int4_view->codes = packed->payload;
            int4_view->scales = scale->payload;
            int4_view->scale_kind = scale_kind;
            int4_view->scale_dtype = scale_dtype;
            int4_view->packed_name = prefix + ".weight_packed";
            int4_view->scale_name = scale_name;
            int4_view->has_weight_shape = true;
        }
        return {Error::ok, {}};
    }

    if (match.scheme == CompressedQuantScheme::fp8_b128x128_block) {
        const auto* weight = lookup.find(prefix + ".weight");
        if (!weight || !is_fp8_e4m3_dtype(weight->wire_dtype) ||
            !has_rank2_shape(*weight, expected_rows, expected_cols)) {
            return {Error::malformed, prefix + ": missing or malformed F8_E4M3 weight [rows, cols]"};
        }
        const RawTensor* scale = nullptr;
        CompressedScaleKind scale_kind = CompressedScaleKind::none;
        std::string scale_name;
        if (auto s = resolve_scale_pair(lookup, prefix, prefix + ".weight_scale", prefix + ".weight_scale_inv",
                                        scale, scale_kind, scale_name);
            !s) {
            return s;
        }
        const std::uint64_t scale_rows = (expected_rows + kFp8BlockSize - 1U) / kFp8BlockSize;
        const std::uint64_t scale_cols = (expected_cols + kFp8BlockSize - 1U) / kFp8BlockSize;
        const auto scale_dtype = parse_float_scale_dtype(scale->wire_dtype);
        if (scale_dtype == CompressedScaleDtype::none ||
            !has_rank2_shape(*scale, scale_rows, scale_cols)) {
            return {Error::malformed,
                    prefix + ": missing or malformed FP8 128x128 block scale (" + scale_name +
                        ") [ceil(rows/128), ceil(cols/128)]"};
        }
        if (out != nullptr) {
            out->scheme = match.scheme;
            out->scale_kind = scale_kind;
            out->scale_dtype = scale_dtype;
            out->expert_layout = CompressedExpertLayout::none;
            out->scale_tensor_name = scale_name;
        }
        if (fp8_view != nullptr) {
            fp8_view->rows = static_cast<std::size_t>(expected_rows);
            fp8_view->cols = static_cast<std::size_t>(expected_cols);
            fp8_view->codes = weight->payload;
            fp8_view->scales = scale->payload;
            fp8_view->scale_kind = scale_kind;
            fp8_view->scale_dtype = scale_dtype;
            fp8_view->weight_name = prefix + ".weight";
            fp8_view->scale_name = scale_name;
        }
        return {Error::ok, {}};
    }

    const auto* weight = lookup.find(prefix + ".weight");
    if (!weight || !is_float_scale_dtype(weight->wire_dtype) ||
        !has_rank2_shape(*weight, expected_rows, expected_cols)) {
        return {Error::malformed, prefix + ": missing or malformed unquantized BF16/F16/F32 weight"};
    }
    if (out != nullptr) {
        out->scheme = CompressedQuantScheme::unquantized;
        out->scale_kind = CompressedScaleKind::none;
        out->scale_dtype = CompressedScaleDtype::none;
        out->expert_layout = CompressedExpertLayout::none;
        out->scale_tensor_name.clear();
    }
    return {Error::ok, {}};
}

Status validate_expert_bank_impl(const CompressedTensorsConfig& config,
                                 const CompressedLookup& lookup,
                                 std::string_view experts_prefix,
                                 CompressedExpertProjection projection,
                                 std::uint64_t expected_experts,
                                 std::uint64_t expected_rows,
                                 std::uint64_t expected_cols,
                                 CompressedModuleValidation* out,
                                 CompressedInt4ExpertBankView* bank_view) {
    if (out != nullptr) *out = {};
    if (bank_view != nullptr) *bank_view = {};
    if (expected_experts == 0U || expected_rows == 0U || expected_cols == 0U) {
        return {Error::unsupported_shape, "compressed-tensors expert bank: empty expected dimensions"};
    }

    const std::string prefix(experts_prefix);
    const std::string_view stem = expert_projection_stem(projection);
    const auto match = classify_compressed_expert_bank(config, experts_prefix, projection);
    if (projection == CompressedExpertProjection::gate_up_proj) {
        const auto m_gate = classify_compressed_module(config, prefix + ".0.gate_proj");
        const auto m_up = classify_compressed_module(config, prefix + ".0.up_proj");
        if (m_gate.scheme != m_up.scheme || m_gate.ignored != m_up.ignored) {
            return {Error::malformed,
                    prefix + ": fused gate_up_proj requires gate_proj and up_proj to share one quant scheme"};
        }
    }

    // 1. Check fused rank-3 bank first: `<prefix>.<stem>_packed` + `<prefix>.<stem>_scale` (or `_scale_inv`).
    const std::string fused_packed_name = prefix + "." + std::string(stem) + "_packed";
    const std::string fused_scale_name = prefix + "." + std::string(stem) + "_scale";
    const std::string fused_scale_inv_name = prefix + "." + std::string(stem) + "_scale_inv";
    const std::string fused_zp_name = prefix + "." + std::string(stem) + "_zero_point";
    const std::string fused_gidx_name = prefix + "." + std::string(stem) + "_g_idx";
    const std::string fused_shape_name = prefix + "." + std::string(stem) + "_shape";
    const std::string fused_weight_name = prefix + "." + std::string(stem);

    if (lookup.find(fused_gidx_name) != nullptr) {
        return {Error::unsupported_arithmetic, fused_gidx_name + ": activation ordering is unsupported"};
    }
    if (const auto* fused_packed = lookup.find(fused_packed_name); fused_packed != nullptr) {
        if (match.scheme != CompressedQuantScheme::int4_g128_pack_quantized) {
            return {Error::malformed,
                    fused_packed_name + ": packed INT4 bank found on a module not classified as INT4 g128"};
        }
        if (expected_cols % kInt4GroupSize != 0U) {
            return {Error::unsupported_shape,
                    fused_packed_name + ": INT4 group-128 requires columns divisible by 128"};
        }
        if (projection == CompressedExpertProjection::gate_up_proj && (expected_rows % 2U) != 0U) {
            return {Error::unsupported_shape,
                    fused_packed_name + ": fused gate_up_proj rows must be even (2 * intermediate)"};
        }
        if (lookup.find(fused_zp_name) != nullptr) {
            return {Error::unsupported_arithmetic,
                    fused_zp_name + ": symmetric INT4 expert bank forbids zero_point"};
        }
        if (fused_packed->wire_dtype != "I32" ||
            !has_rank3_shape(*fused_packed, expected_experts, expected_rows, expected_cols / kInt4PackFactor)) {
            return {Error::malformed,
                    fused_packed_name + ": expected I32 [experts, rows, cols/8]"};
        }
        const RawTensor* scale = nullptr;
        CompressedScaleKind scale_kind = CompressedScaleKind::none;
        std::string scale_name;
        if (auto s = resolve_scale_pair(lookup, prefix + "." + std::string(stem),
                                        fused_scale_name, fused_scale_inv_name, scale, scale_kind, scale_name);
            !s) {
            return s;
        }
        const auto scale_dtype = parse_float_scale_dtype(scale->wire_dtype);
        if (scale_dtype == CompressedScaleDtype::none ||
            !has_rank3_shape(*scale, expected_experts, expected_rows, expected_cols / kInt4GroupSize)) {
            return {Error::malformed,
                    scale_name + ": expected BF16/F16/F32 [experts, rows, cols/128]"};
        }
        // Optional `_shape` tensor: if present, validate its payload matches [experts, rows, cols] or [rows, cols].
        if (const auto* shape = lookup.find(fused_shape_name); shape != nullptr) {
            if (shape->wire_dtype != "I64" || shape->opaque() || shape->shape.rank != 1U ||
                (shape->shape.dims[0] != 2U && shape->shape.dims[0] != 3U)) {
                return {Error::malformed, fused_shape_name + ": expected I64[2] or I64[3]"};
            }
            if (shape->payload.source) {
                std::vector<Byte> raw(static_cast<std::size_t>(shape->payload.range.bytes));
                if (auto s = read_slice(shape->payload, raw); !s) return s;
                std::int64_t dims[3]{};
                std::memcpy(dims, raw.data(), raw.size());
                const bool ok2 = shape->shape.dims[0] == 2U && dims[0] >= 0 && dims[1] >= 0 &&
                                 static_cast<std::uint64_t>(dims[0]) == expected_rows &&
                                 static_cast<std::uint64_t>(dims[1]) == expected_cols;
                const bool ok3 = shape->shape.dims[0] == 3U && dims[0] >= 0 && dims[1] >= 0 && dims[2] >= 0 &&
                                 static_cast<std::uint64_t>(dims[0]) == expected_experts &&
                                 static_cast<std::uint64_t>(dims[1]) == expected_rows &&
                                 static_cast<std::uint64_t>(dims[2]) == expected_cols;
                if (!ok2 && !ok3) {
                    return {Error::malformed, fused_shape_name + ": shape payload disagrees with expected bank shape"};
                }
            }
        }
        if (out != nullptr) {
            out->scheme = CompressedQuantScheme::int4_g128_pack_quantized;
            out->scale_kind = scale_kind;
            out->scale_dtype = scale_dtype;
            out->expert_layout = CompressedExpertLayout::fused_bank_3d;
            out->scale_tensor_name = scale_name;
        }
        if (bank_view != nullptr) {
            bank_view->experts = static_cast<std::size_t>(expected_experts);
            bank_view->rows = static_cast<std::size_t>(expected_rows);
            bank_view->cols = static_cast<std::size_t>(expected_cols);
            bank_view->codes = fused_packed->payload;
            bank_view->scales = scale->payload;
            bank_view->scale_kind = scale_kind;
            bank_view->scale_dtype = scale_dtype;
            bank_view->packed_name = fused_packed_name;
            bank_view->scale_name = scale_name;
            bank_view->fused_gate_up = (projection == CompressedExpertProjection::gate_up_proj);
        }
        return {Error::ok, {}};
    }

    // 2. Unquantized fused rank-3 bank (e.g., ignored layer 42 MTP experts if stored fused as BF16/F16/F32).
    if (const auto* fused_w = lookup.find(fused_weight_name); fused_w != nullptr) {
        if (match.scheme != CompressedQuantScheme::unquantized) {
            return {Error::malformed,
                    fused_weight_name + ": unquantized fused expert bank disagrees with quantized config"};
        }
        if (!is_float_scale_dtype(fused_w->wire_dtype) ||
            !has_rank3_shape(*fused_w, expected_experts, expected_rows, expected_cols)) {
            return {Error::malformed, fused_weight_name + ": expected BF16/F16/F32 [experts, rows, cols]"};
        }
        if (out != nullptr) {
            out->scheme = CompressedQuantScheme::unquantized;
            out->scale_kind = CompressedScaleKind::none;
            out->scale_dtype = CompressedScaleDtype::none;
            out->expert_layout = CompressedExpertLayout::fused_bank_3d;
            out->scale_tensor_name.clear();
        }
        return {Error::ok, {}};
    }

    // 3. Per-expert rank-2 layout: `<prefix>.{e}.{gate_proj,up_proj,down_proj}.*`.
    if (bank_view != nullptr) {
        return {Error::unsupported_shape,
                fused_packed_name + ": fused rank-3 bank absent (use bind_compressed_int4_matrix for per-expert 2D layout)"};
    }

    CompressedModuleValidation first_val{};
    for (std::uint64_t e = 0; e < expected_experts; ++e) {
        const std::string ep = prefix + "." + std::to_string(e) + ".";
        if (projection == CompressedExpertProjection::gate_up_proj) {
            if ((expected_rows % 2U) != 0U) {
                return {Error::unsupported_shape,
                        prefix + ": gate_up_proj rows must be even for per-expert gate_proj + up_proj"};
            }
            const std::uint64_t half_rows = expected_rows / 2U;
            CompressedModuleValidation vg{}, vu{};
            if (auto s = validate_module_impl(config, lookup, ep + "gate_proj", half_rows, expected_cols,
                                              &vg, nullptr, nullptr);
                !s) {
                return s;
            }
            if (auto s = validate_module_impl(config, lookup, ep + "up_proj", half_rows, expected_cols,
                                              &vu, nullptr, nullptr);
                !s) {
                return s;
            }
            if (vg.scheme != vu.scheme || vg.scale_kind != vu.scale_kind || vg.scale_dtype != vu.scale_dtype) {
                return {Error::malformed, ep + ": gate_proj and up_proj quantization metadata disagree"};
            }
            if (e == 0U) first_val = vg;
            else if (vg.scheme != first_val.scheme || vg.scale_kind != first_val.scale_kind ||
                     vg.scale_dtype != first_val.scale_dtype) {
                return {Error::malformed, ep + ": per-expert quantization metadata disagrees with expert 0"};
            }
        } else {
            CompressedModuleValidation ve{};
            if (auto s = validate_module_impl(config, lookup, ep + std::string(stem), expected_rows, expected_cols,
                                              &ve, nullptr, nullptr);
                !s) {
                return s;
            }
            if (e == 0U) first_val = ve;
            else if (ve.scheme != first_val.scheme || ve.scale_kind != first_val.scale_kind ||
                     ve.scale_dtype != first_val.scale_dtype) {
                return {Error::malformed, ep + ": per-expert quantization metadata disagrees with expert 0"};
            }
        }
    }
    if (out != nullptr) {
        *out = first_val;
        out->expert_layout = CompressedExpertLayout::per_expert_2d;
    }
    return {Error::ok, {}};
}

}  // namespace

Status parse_compressed_tensors_config(std::string_view config_json, CompressedTensorsConfig& out) {
    out = CompressedTensorsConfig{};
    try {
        const auto root = serve::parse_json_unique(config_json, kMaxConfigBytes, kMaxConfigValues);
        if (!root.is_object()) return {Error::malformed, "compressed-tensors: expected JSON object"};

        const serve::Json* qc = root.find("quantization_config");
        if (qc) {
            if (!qc->is_object()) return {Error::malformed, "quantization_config: expected JSON object"};
        } else {
            qc = &root;
        }

        const auto* method = qc->find("quant_method");
        if (!method || !method->is_string())
            return {Error::malformed, "quantization_config: missing string quant_method"};
        out.quant_method = method->as_string();
        if (out.quant_method != "compressed-tensors") {
            return {Error::unknown_format,
                    "unsupported quant_method '" + out.quant_method + "' (expected 'compressed-tensors')"};
        }

        if (const auto* fmt = qc->find("format"); fmt && !fmt->is_null()) {
            if (!fmt->is_string()) return {Error::malformed, "quantization_config.format: expected string"};
            out.format = fmt->as_string();
        }
        if (const auto* status = qc->find("quantization_status"); status && !status->is_null()) {
            if (!status->is_string())
                return {Error::malformed, "quantization_config.quantization_status: expected string"};
            out.quantization_status = status->as_string();
            if (out.quantization_status != "compressed") {
                return {Error::unsupported_arithmetic,
                        "unsupported quantization_status '" + out.quantization_status + "' (expected 'compressed')"};
            }
        }
        if (const auto* kv = qc->find("kv_cache_scheme"); kv && !kv->is_null()) {
            return {Error::unsupported_arithmetic, "compressed-tensors: kv_cache_scheme is unsupported"};
        }
        if (auto s = validate_no_actorder(qc->find("actorder"), "quantization_config.actorder"); !s) return s;

        auto compiled = std::make_shared<CompressedTensorsConfig::CompiledPatterns>();
        const auto* groups = qc->find("config_groups");
        if (!groups || !groups->is_object() || groups->as_object().empty())
            return {Error::malformed, "quantization_config.config_groups: expected non-empty object"};
        for (const auto& [name, obj] : groups->as_object()) {
            if (auto s = parse_group_recursive(name, obj, out.format, out.groups, compiled->group_targets); !s)
                return s;
        }

        if (const auto* ignore = qc->find("ignore"); ignore && !ignore->is_null()) {
            if (!ignore->is_array()) return {Error::malformed, "quantization_config.ignore: expected array"};
            compiled->ignore.reserve(ignore->as_array().size());
            for (const auto& entry : ignore->as_array()) {
                if (!entry.is_string()) return {Error::malformed, "quantization_config.ignore: expected string"};
                CompiledPatternEntry pat;
                if (auto s = compile_pattern(entry.as_string(), "quantization_config.ignore", pat); !s) return s;
                out.ignore.push_back(entry.as_string());
                compiled->ignore.push_back(std::move(pat));
            }
        }
        out.compiled_patterns = std::move(compiled);

        return {Error::ok, {}};
    } catch (const std::exception& e) {
        return {Error::malformed, e.what()};
    }
}

CompressedModuleMatch classify_compressed_module(const CompressedTensorsConfig& config,
                                                 std::string_view module_name) {
    const auto* compiled = config.compiled_patterns.get();
    for (std::size_t i = 0; i < config.ignore.size(); ++i) {
        const CompiledPatternEntry* cached =
            (compiled && i < compiled->ignore.size()) ? &compiled->ignore[i] : nullptr;
        if (pattern_matches(config.ignore[i], cached, module_name)) {
            return {CompressedQuantScheme::unquantized, {}, true};
        }
    }
    for (std::size_t g = 0; g < config.groups.size(); ++g) {
        const auto& group = config.groups[g];
        const auto* group_cached =
            (compiled && g < compiled->group_targets.size()) ? &compiled->group_targets[g] : nullptr;
        for (std::size_t t = 0; t < group.targets.size(); ++t) {
            const CompiledPatternEntry* cached =
                (group_cached && t < group_cached->size()) ? &(*group_cached)[t] : nullptr;
            if (pattern_matches(group.targets[t], cached, module_name)) {
                return {group.scheme, group.name, false};
            }
        }
    }
    return {CompressedQuantScheme::unquantized, {}, false};
}

CompressedModuleMatch classify_compressed_expert_bank(const CompressedTensorsConfig& config,
                                                      std::string_view experts_prefix,
                                                      CompressedExpertProjection projection) {
    const std::string base(experts_prefix);
    if (projection == CompressedExpertProjection::gate_up_proj) {
        const auto gate = classify_compressed_module(config, base + ".0.gate_proj");
        const auto up = classify_compressed_module(config, base + ".0.up_proj");
        if (gate.ignored || up.ignored) {
            return {CompressedQuantScheme::unquantized, {}, gate.ignored && up.ignored};
        }
        if (gate.scheme == up.scheme && gate.group_name == up.group_name) {
            return gate;
        }
        return {CompressedQuantScheme::unquantized, {}, false};
    }
    return classify_compressed_module(config, base + ".0." + std::string(expert_projection_stem(projection)));
}

Status validate_compressed_module_tensors(const CompressedTensorsConfig& config,
                                          const TensorIndex& index,
                                          std::string_view module_name,
                                          std::uint64_t expected_rows,
                                          std::uint64_t expected_cols,
                                          CompressedModuleValidation* out) {
    return validate_module_impl(config, CompressedLookup{&index, nullptr}, module_name, expected_rows, expected_cols,
                                out, nullptr, nullptr);
}

Status validate_compressed_module_tensors(const CompressedTensorsConfig& config,
                                          const PackCheckpoint& checkpoint,
                                          std::string_view module_name,
                                          std::uint64_t expected_rows,
                                          std::uint64_t expected_cols,
                                          CompressedModuleValidation* out) {
    return validate_module_impl(config, CompressedLookup{nullptr, &checkpoint}, module_name, expected_rows, expected_cols,
                                out, nullptr, nullptr);
}

Status validate_compressed_expert_bank(const CompressedTensorsConfig& config,
                                       const TensorIndex& index,
                                       std::string_view experts_prefix,
                                       CompressedExpertProjection projection,
                                       std::uint64_t expected_experts,
                                       std::uint64_t expected_rows,
                                       std::uint64_t expected_cols,
                                       CompressedModuleValidation* out) {
    return validate_expert_bank_impl(config, CompressedLookup{&index, nullptr}, experts_prefix, projection,
                                     expected_experts, expected_rows, expected_cols, out, nullptr);
}

Status validate_compressed_expert_bank(const CompressedTensorsConfig& config,
                                       const PackCheckpoint& checkpoint,
                                       std::string_view experts_prefix,
                                       CompressedExpertProjection projection,
                                       std::uint64_t expected_experts,
                                       std::uint64_t expected_rows,
                                       std::uint64_t expected_cols,
                                       CompressedModuleValidation* out) {
    return validate_expert_bank_impl(config, CompressedLookup{nullptr, &checkpoint}, experts_prefix, projection,
                                     expected_experts, expected_rows, expected_cols, out, nullptr);
}

Status CompressedInt4ExpertBankView::expert_row_window(std::size_t expert,
                                                       std::size_t first_row,
                                                       std::size_t row_count,
                                                       CompressedInt4MatrixView& out) const {
    out = {};
    const std::size_t s_elem = int4_g128::scale_dtype_bytes(scale_dtype);
    if (experts == 0U || rows == 0U || cols == 0U || cols % kInt4GroupSize != 0U || s_elem == 0U) {
        return {Error::unsupported_shape, "INT4 expert bank view is uninitialized or invalid"};
    }
    if (expert >= experts || row_count == 0U || first_row > rows || row_count > rows - first_row) {
        return {Error::unsupported_shape, "INT4 expert bank row window out of bounds"};
    }
    const std::uint64_t code_row_bytes = (cols / kInt4PackFactor) * 4U;
    const std::uint64_t scale_row_bytes = (cols / kInt4GroupSize) * s_elem;
    const std::uint64_t code_expert_bytes = std::uint64_t{rows} * code_row_bytes;
    const std::uint64_t scale_expert_bytes = std::uint64_t{rows} * scale_row_bytes;

    Slice c_sub{}, s_sub{};
    if (auto st = subslice(codes, {expert * code_expert_bytes + first_row * code_row_bytes,
                                   row_count * code_row_bytes}, c_sub);
        !st) {
        return st;
    }
    if (auto st = subslice(scales, {expert * scale_expert_bytes + first_row * scale_row_bytes,
                                    row_count * scale_row_bytes}, s_sub);
        !st) {
        return st;
    }
    out.rows = row_count;
    out.cols = cols;
    out.codes = std::move(c_sub);
    out.scales = std::move(s_sub);
    out.scale_kind = scale_kind;
    out.scale_dtype = scale_dtype;
    out.packed_name = packed_name + "#" + std::to_string(expert);
    out.scale_name = scale_name + "#" + std::to_string(expert);
    out.has_weight_shape = false;
    return {Error::ok, {}};
}

Status CompressedInt4ExpertBankView::expert_slice(std::size_t expert, CompressedInt4MatrixView& out) const {
    return expert_row_window(expert, 0U, rows, out);
}

Status bind_compressed_fp8_matrix(const CompressedTensorsConfig& config,
                                  const TensorIndex& index,
                                  std::string_view module_name,
                                  std::uint64_t expected_rows,
                                  std::uint64_t expected_cols,
                                  CompressedFp8MatrixView& out) {
    CompressedModuleValidation val{};
    if (auto s = validate_module_impl(config, CompressedLookup{&index, nullptr}, module_name, expected_rows, expected_cols,
                                      &val, &out, nullptr);
        !s) {
        return s;
    }
    if (val.scheme != CompressedQuantScheme::fp8_b128x128_block) {
        out = {};
        return {Error::unknown_format, std::string(module_name) + ": module is not FP8 128x128 block-quantized"};
    }
    return {Error::ok, {}};
}

Status bind_compressed_fp8_matrix(const CompressedTensorsConfig& config,
                                  const PackCheckpoint& checkpoint,
                                  std::string_view module_name,
                                  std::uint64_t expected_rows,
                                  std::uint64_t expected_cols,
                                  CompressedFp8MatrixView& out) {
    CompressedModuleValidation val{};
    if (auto s = validate_module_impl(config, CompressedLookup{nullptr, &checkpoint}, module_name, expected_rows,
                                      expected_cols, &val, &out, nullptr);
        !s) {
        return s;
    }
    if (val.scheme != CompressedQuantScheme::fp8_b128x128_block) {
        out = {};
        return {Error::unknown_format, std::string(module_name) + ": module is not FP8 128x128 block-quantized"};
    }
    return {Error::ok, {}};
}

Status bind_compressed_int4_matrix(const CompressedTensorsConfig& config,
                                   const TensorIndex& index,
                                   std::string_view module_name,
                                   std::uint64_t expected_rows,
                                   std::uint64_t expected_cols,
                                   CompressedInt4MatrixView& out) {
    CompressedModuleValidation val{};
    if (auto s = validate_module_impl(config, CompressedLookup{&index, nullptr}, module_name, expected_rows, expected_cols,
                                      &val, nullptr, &out);
        !s) {
        return s;
    }
    if (val.scheme != CompressedQuantScheme::int4_g128_pack_quantized) {
        out = {};
        return {Error::unknown_format, std::string(module_name) + ": module is not INT4 g128 pack-quantized"};
    }
    return {Error::ok, {}};
}

Status bind_compressed_int4_matrix(const CompressedTensorsConfig& config,
                                   const PackCheckpoint& checkpoint,
                                   std::string_view module_name,
                                   std::uint64_t expected_rows,
                                   std::uint64_t expected_cols,
                                   CompressedInt4MatrixView& out) {
    CompressedModuleValidation val{};
    if (auto s = validate_module_impl(config, CompressedLookup{nullptr, &checkpoint}, module_name, expected_rows,
                                      expected_cols, &val, nullptr, &out);
        !s) {
        return s;
    }
    if (val.scheme != CompressedQuantScheme::int4_g128_pack_quantized) {
        out = {};
        return {Error::unknown_format, std::string(module_name) + ": module is not INT4 g128 pack-quantized"};
    }
    return {Error::ok, {}};
}

Status bind_compressed_int4_expert_bank(const CompressedTensorsConfig& config,
                                        const TensorIndex& index,
                                        std::string_view experts_prefix,
                                        CompressedExpertProjection projection,
                                        std::uint64_t expected_experts,
                                        std::uint64_t expected_rows,
                                        std::uint64_t expected_cols,
                                        CompressedInt4ExpertBankView& out) {
    return validate_expert_bank_impl(config, CompressedLookup{&index, nullptr}, experts_prefix, projection,
                                     expected_experts, expected_rows, expected_cols, nullptr, &out);
}

Status bind_compressed_int4_expert_bank(const CompressedTensorsConfig& config,
                                        const PackCheckpoint& checkpoint,
                                        std::string_view experts_prefix,
                                        CompressedExpertProjection projection,
                                        std::uint64_t expected_experts,
                                        std::uint64_t expected_rows,
                                        std::uint64_t expected_cols,
                                        CompressedInt4ExpertBankView& out) {
    return validate_expert_bank_impl(config, CompressedLookup{nullptr, &checkpoint}, experts_prefix, projection,
                                     expected_experts, expected_rows, expected_cols, nullptr, &out);
}

Status decode_compressed_fp8_matrix(const CompressedFp8MatrixView& view, std::vector<float>& out) {
    using Block = BlockScaledE4M3<128, 128, float>;
    const std::size_t s_elem = int4_g128::scale_dtype_bytes(view.scale_dtype);
    constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (view.rows == 0U || view.cols == 0U || view.cols > limit || view.rows > limit / view.cols || s_elem == 0U) {
        return {Error::unsupported_shape, "decode_compressed_fp8_matrix: invalid geometry or scale dtype"};
    }
    const std::size_t count = view.rows * view.cols;
    const std::size_t s_rows = Block::scale_rows(view.rows);
    const std::size_t s_cols = Block::scale_columns(view.cols);
    const std::size_t s_count = s_rows * s_cols;
    if (view.codes.range.bytes != count || view.scales.range.bytes != s_count * s_elem) {
        return {Error::malformed, "decode_compressed_fp8_matrix: payload sizes disagree with geometry"};
    }
    std::vector<std::uint8_t> codes(count);
    std::vector<std::uint8_t> scale_raw(s_count * s_elem);
    if (auto s = read_slice(view.codes, std::as_writable_bytes(std::span(codes))); !s) return s;
    if (auto s = read_slice(view.scales, std::as_writable_bytes(std::span(scale_raw))); !s) return s;
    for (const auto c : codes) {
        if (scalar_float::e4m3_is_nan(c)) {
            return {Error::malformed, "decode_compressed_fp8_matrix: FP8 code must be finite E4M3"};
        }
    }
    std::vector<float> scales(s_count);
    for (std::size_t i = 0; i < s_count; ++i) {
        const float sv = int4_g128::decode_scale(scale_raw.data() + i * s_elem, view.scale_dtype);
        if (!int4_g128::is_finite_f32(sv)) {
            return {Error::malformed, "decode_compressed_fp8_matrix: FP8 block scale must be finite"};
        }
        scales[i] = sv;
    }
    std::vector<float> matrix(count);
    const Block fp8(codes, scales, view.rows, view.cols);
    for (std::size_t r = 0; r < view.rows; ++r) {
        fp8.decode_row(r, std::span(matrix).subspan(r * view.cols, view.cols));
    }
    out = std::move(matrix);
    return {Error::ok, {}};
}

Status decode_compressed_int4_row(const CompressedInt4MatrixView& view, std::size_t row, std::span<float> out) {
    const std::size_t s_elem = int4_g128::scale_dtype_bytes(view.scale_dtype);
    if (view.rows == 0U || view.cols == 0U || view.cols % kInt4GroupSize != 0U || s_elem == 0U ||
        row >= view.rows || out.size() != view.cols) {
        return {Error::unsupported_shape, "decode_compressed_int4_row: invalid geometry or row index"};
    }
    const std::size_t code_row_bytes = (view.cols / kInt4PackFactor) * 4U;
    const std::size_t scale_row_bytes = (view.cols / kInt4GroupSize) * s_elem;
    Slice c_row{}, s_row{};
    if (auto st = subslice(view.codes, {row * code_row_bytes, code_row_bytes}, c_row); !st) return st;
    if (auto st = subslice(view.scales, {row * scale_row_bytes, scale_row_bytes}, s_row); !st) return st;
    std::vector<std::uint8_t> packed(code_row_bytes);
    std::vector<std::uint8_t> scales(scale_row_bytes);
    if (auto st = read_slice(c_row, std::as_writable_bytes(std::span(packed))); !st) return st;
    if (auto st = read_slice(s_row, std::as_writable_bytes(std::span(scales))); !st) return st;
    if (!int4_g128::unpack_wire_row(packed, scales, view.scale_dtype, view.cols, out)) {
        return {Error::malformed, "decode_compressed_int4_row: malformed payload or non-finite scale"};
    }
    return {Error::ok, {}};
}

Status decode_compressed_int4_matrix(const CompressedInt4MatrixView& view, std::vector<float>& out) {
    const std::size_t s_elem = int4_g128::scale_dtype_bytes(view.scale_dtype);
    constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(float);
    if (view.rows == 0U || view.cols == 0U || view.cols % kInt4GroupSize != 0U || s_elem == 0U ||
        view.cols > limit || view.rows > limit / view.cols) {
        return {Error::unsupported_shape, "decode_compressed_int4_matrix: invalid geometry or scale dtype"};
    }
    const std::size_t code_row_bytes = (view.cols / kInt4PackFactor) * 4U;
    const std::size_t scale_row_bytes = (view.cols / kInt4GroupSize) * s_elem;
    if (view.codes.range.bytes != view.rows * code_row_bytes ||
        view.scales.range.bytes != view.rows * scale_row_bytes) {
        return {Error::malformed, "decode_compressed_int4_matrix: payload sizes disagree with geometry"};
    }
    std::vector<std::uint8_t> packed(static_cast<std::size_t>(view.codes.range.bytes));
    std::vector<std::uint8_t> scales(static_cast<std::size_t>(view.scales.range.bytes));
    if (auto st = read_slice(view.codes, std::as_writable_bytes(std::span(packed))); !st) return st;
    if (auto st = read_slice(view.scales, std::as_writable_bytes(std::span(scales))); !st) return st;
    std::vector<float> matrix(view.rows * view.cols);
    for (std::size_t r = 0; r < view.rows; ++r) {
        if (!int4_g128::unpack_wire_row(
                std::span(packed).subspan(r * code_row_bytes, code_row_bytes),
                std::span(scales).subspan(r * scale_row_bytes, scale_row_bytes),
                view.scale_dtype, view.cols,
                std::span(matrix).subspan(r * view.cols, view.cols))) {
            return {Error::malformed, "decode_compressed_int4_matrix: non-finite scale at row " + std::to_string(r)};
        }
    }
    out = std::move(matrix);
    return {Error::ok, {}};
}

Status unpack_int4_g128_row(std::span<const std::int32_t> packed_row,
                            std::span<const float> scale_row,
                            std::span<float> out) {
    if (out.empty() || out.size() % kInt4GroupSize != 0U)
        return {Error::unsupported_shape, "unpack_int4_g128_row: output width must be a positive multiple of 128"};
    if (packed_row.size() != out.size() / kInt4PackFactor)
        return {Error::unsupported_shape, "unpack_int4_g128_row: packed_row length mismatch"};
    if (scale_row.size() != out.size() / kInt4GroupSize)
        return {Error::unsupported_shape, "unpack_int4_g128_row: scale_row length mismatch"};

    for (std::size_t col = 0; col < out.size(); col += kInt4PackFactor) {
        const std::uint32_t word = static_cast<std::uint32_t>(packed_row[col / kInt4PackFactor]);
        const float scale = scale_row[col / kInt4GroupSize];
        for (std::size_t j = 0; j < kInt4PackFactor; ++j) {
            out[col + j] = static_cast<float>(int4_g128::decode_nibble(word, static_cast<unsigned>(j))) * scale;
        }
    }
    return {Error::ok, {}};
}

}  // namespace strix::weight
