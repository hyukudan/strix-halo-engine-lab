#include "strix/weight/compressed_tensors.hpp"

#include "strix/serve/json.hpp"

#include <array>
#include <cstdint>
#include <cstring>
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
constexpr std::uint64_t kInt4PackFactor = 8U;
constexpr std::uint64_t kInt4GroupSize = 128U;
constexpr std::uint64_t kFp8BlockSize = 128U;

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
            return std::regex_search(module_name.begin(), module_name.end(), *cached->regex);
        }
        const std::regex re(std::string(pattern.substr(3)), std::regex::ECMAScript);
        return std::regex_search(module_name.begin(), module_name.end(), re);
    }
    return pattern == module_name;
}

const RawTensor* find_tensor(const TensorIndex& index, std::string_view name) {
    for (const auto& t : index.tensors) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

bool is_float_scale_dtype(std::string_view dtype) {
    return dtype == "F32" || dtype == "BF16" || dtype == "F16";
}

bool is_fp8_e4m3_dtype(std::string_view dtype) {
    return dtype == "F8_E4M3" || dtype == "F8_E4M3FN";
}

bool has_rank2_shape(const RawTensor& t, std::uint64_t r, std::uint64_t c) {
    return !t.opaque() && t.shape.rank == 2U && t.shape.dims[0] == r && t.shape.dims[1] == c;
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

Status validate_compressed_module_tensors(const CompressedTensorsConfig& config,
                                          const TensorIndex& index,
                                          std::string_view module_name,
                                          std::uint64_t expected_rows,
                                          std::uint64_t expected_cols,
                                          CompressedModuleValidation* out) {
    if (out != nullptr) *out = {};
    if (expected_rows == 0U || expected_cols == 0U)
        return {Error::unsupported_shape, "compressed-tensors: empty expected matrix shape"};

    const auto match = classify_compressed_module(config, module_name);
    const std::string prefix(module_name);

    if (find_tensor(index, prefix + ".weight_g_idx") != nullptr) {
        return {Error::unsupported_arithmetic,
                prefix + ": weight_g_idx (activation ordering) is unsupported"};
    }

    if (match.scheme == CompressedQuantScheme::int4_g128_pack_quantized) {
        if (expected_cols % kInt4GroupSize != 0U) {
            return {Error::unsupported_shape,
                    prefix + ": INT4 group-128 requires columns divisible by 128"};
        }
        const auto* packed = find_tensor(index, prefix + ".weight_packed");
        const auto* scale = find_tensor(index, prefix + ".weight_scale");
        const auto* shape = find_tensor(index, prefix + ".weight_shape");
        if (find_tensor(index, prefix + ".weight_zero_point") != nullptr) {
            return {Error::unsupported_arithmetic,
                    prefix + ": symmetric INT4 pack-quantized forbids weight_zero_point"};
        }
        if (!packed || packed->wire_dtype != "I32" ||
            !has_rank2_shape(*packed, expected_rows, expected_cols / kInt4PackFactor)) {
            return {Error::malformed,
                    prefix + ": missing or malformed I32 weight_packed [rows, cols/8]"};
        }
        if (!scale || !is_float_scale_dtype(scale->wire_dtype) ||
            !has_rank2_shape(*scale, expected_rows, expected_cols / kInt4GroupSize)) {
            return {Error::malformed,
                    prefix + ": missing or malformed weight_scale [rows, cols/128]"};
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
            out->scale_kind = CompressedScaleKind::weight_scale;
            out->scale_tensor_name = prefix + ".weight_scale";
        }
        return {Error::ok, {}};
    }

    if (match.scheme == CompressedQuantScheme::fp8_b128x128_block) {
        const auto* weight = find_tensor(index, prefix + ".weight");
        if (!weight || !is_fp8_e4m3_dtype(weight->wire_dtype) ||
            !has_rank2_shape(*weight, expected_rows, expected_cols)) {
            return {Error::malformed, prefix + ": missing or malformed F8_E4M3 weight [rows, cols]"};
        }
        const auto* direct_scale = find_tensor(index, prefix + ".weight_scale");
        const auto* inv_scale = find_tensor(index, prefix + ".weight_scale_inv");
        if (direct_scale && inv_scale) {
            return {Error::malformed,
                    prefix + ": ambiguous FP8 block scale (both weight_scale and weight_scale_inv present)"};
        }
        const bool is_inv = (direct_scale == nullptr && inv_scale != nullptr);
        const auto* scale = is_inv ? inv_scale : direct_scale;
        const std::uint64_t scale_rows = (expected_rows + kFp8BlockSize - 1U) / kFp8BlockSize;
        const std::uint64_t scale_cols = (expected_cols + kFp8BlockSize - 1U) / kFp8BlockSize;
        if (!scale || !is_float_scale_dtype(scale->wire_dtype) ||
            !has_rank2_shape(*scale, scale_rows, scale_cols)) {
            return {Error::malformed,
                    prefix + ": missing or malformed FP8 128x128 block scale (" +
                        (is_inv ? "weight_scale_inv" : "weight_scale") +
                        ") [ceil(rows/128), ceil(cols/128)]"};
        }
        if (out != nullptr) {
            out->scheme = match.scheme;
            out->scale_kind = is_inv ? CompressedScaleKind::weight_scale_inv : CompressedScaleKind::weight_scale;
            out->scale_tensor_name = is_inv ? (prefix + ".weight_scale_inv") : (prefix + ".weight_scale");
        }
        return {Error::ok, {}};
    }

    const auto* weight = find_tensor(index, prefix + ".weight");
    if (!weight || !is_float_scale_dtype(weight->wire_dtype) ||
        !has_rank2_shape(*weight, expected_rows, expected_cols)) {
        return {Error::malformed, prefix + ": missing or malformed unquantized BF16/F16/F32 weight"};
    }
    if (out != nullptr) {
        out->scheme = CompressedQuantScheme::unquantized;
        out->scale_kind = CompressedScaleKind::none;
        out->scale_tensor_name.clear();
    }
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
            const int signed_q = static_cast<int>((word >> (4U * j)) & 0xFU) - 8;
            out[col + j] = static_cast<float>(signed_q) * scale;
        }
    }
    return {Error::ok, {}};
}

}  // namespace strix::weight
