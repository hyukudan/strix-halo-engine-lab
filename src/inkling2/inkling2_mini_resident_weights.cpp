#include "inkling2_mini_resident_weights.hpp"
#include "inkling2_mini_attention_prepare.hpp"
#include "strix/weight/formats/microscaled_pack.hpp"

#include <algorithm>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::inkling2 {
namespace {

constexpr std::array kProjections{MiniExpertProjection::gate_up, MiniExpertProjection::down};

void check(weight::Status status) {
    if (!status) throw std::runtime_error("Inkling 2 Mini resident weights: " + status.detail);
}

std::array<weight::microscaled::Affine4SlabSource, 2> affine_bank(const std::filesystem::path& path, unsigned layer,
                                                                std::string& revision) {
    weight::TensorIndex index;
    weight::SafetensorsIndexLimits limits;
    limits.max_header_bytes = 64U * 1024U;
    limits.max_tensors = 8U;
    limits.max_metadata_entries = 16U;
    check(weight::load_safetensors(path, index, limits));
    const auto value = [&](std::string_view key) -> std::string_view {
        if (const auto* item = weight::tensor_metadata(index, key)) return *item;
        return {};
    };
    const auto source_revision = value("checkpoint_revision");
    if (value("format") != "inkling-c1-g16-v1" || value("layer") != std::to_string(layer) ||
        value("experts") != std::to_string(kExperts) || value("w13_layout") != "gate-up-interleaved" ||
        source_revision.empty() || (!revision.empty() && source_revision != revision))
        throw std::invalid_argument("Inkling 2 Mini: invalid affine4 bank metadata in " + path.string());
    revision = source_revision;

    using weight::TensorSpec;
    std::array<TensorSpec, 8> specs;
    for (unsigned i = 0; i < kProjections.size(); ++i) {
        const auto shape = mini_expert_geometry(kProjections[i]);
        const std::string prefix = i == 0U ? "w13." : "w2.";
        specs[4U * i] = {prefix + "packed", "U8", {kExperts, shape.outputs, shape.inputs / 2U}};
        specs[4U * i + 1U] = {prefix + "tags", "U8", {kExperts, shape.outputs, shape.inputs / 16U}};
        specs[4U * i + 2U] = {prefix + "scales", "F16", {kExperts, shape.outputs}};
        specs[4U * i + 3U] = {prefix + "table", "F16", {kExperts, 256U, 2U}};
    }
    weight::TensorLookup tensors;
    check(tensors.bind(std::move(index), {weight::Container::safetensors, "safetensors@1", specs, {}}));
    std::array<weight::microscaled::Affine4SlabSource, 2> result;
    for (unsigned i = 0; i < result.size(); ++i) {
        auto& slab = result[i];
        check(tensors.slice(specs[4U * i].name, slab.codes));
        check(tensors.slice(specs[4U * i + 1U].name, slab.tags));
        check(tensors.slice(specs[4U * i + 2U].name, slab.row_scales));
        check(tensors.slice(specs[4U * i + 3U].name, slab.table));
    }
    return result;
}

bool attention_only_q8(weight::RoleStorage storage) {
    return storage.attention == weight::kQ8WeightStorage && storage.head == weight::kBf16WeightStorage;
}

// compact_gate: the policy names a storage for the attention output gate (weight::RoleStorage::gate).
bool compact_attention_projection(MiniAttentionProjection role, bool all_q8_weight_projections, bool compact_gate = false) {
    using Role = MiniAttentionProjection;
    return role == Role::query || role == Role::key || role == Role::value || role == Role::output ||
           (compact_gate && role == Role::output_gate) || (all_q8_weight_projections && role != Role::relative_bias);
}

// "layers.<physical>.attn.gate_attn.weight": the attention output gate of the naming map (MiniAttentionProjection::output_gate).
bool is_attention_gate_tensor(std::string_view name) {
    constexpr std::string_view layers = "layers.";
    if (!name.starts_with(layers)) return false;
    const auto dot = name.find('.', layers.size());
    return dot != std::string_view::npos &&
           name.substr(dot + 1U) == mini_attention_projection_spec(MiniAttentionProjection::output_gate).tensor_suffix;
}

// binding: the shared weight::AttentionScope of a policy reads the tagged role and the layer class; Inkling names its
// global (full-context) layers (is_full_attention) and maps its projection roles.
weight::Role attention_weight_role(MiniAttentionProjection role) {
    using Role = MiniAttentionProjection;
    return role == Role::query ? weight::Role::attention_q : role == Role::key ? weight::Role::attention_k
         : role == Role::value ? weight::Role::attention_v : role == Role::output ? weight::Role::attention_o
         : weight::Role::auxiliary;
}

// The physical layer of a "layers.<n>.<suffix>" tensor (nullopt: not a layer tensor).
std::optional<unsigned> layer_of(std::string_view name) {
    constexpr std::string_view layers = "layers.";
    if (!name.starts_with(layers)) return std::nullopt;
    std::size_t i = layers.size();
    if (i >= name.size() || name[i] < '0' || name[i] > '9') return std::nullopt;
    unsigned layer = 0U;
    for (; i < name.size() && name[i] >= '0' && name[i] <= '9'; ++i) layer = layer * 10U + unsigned(name[i] - '0');
    return i < name.size() && name[i] == '.' ? std::optional(layer) : std::nullopt;
}

bool is_compact_q8_attention_tensor(std::string_view name) {
    constexpr std::string_view layers = "layers.";
    if (!name.starts_with(layers)) return false;
    const auto dot = name.find('.', layers.size());
    if (dot == std::string_view::npos) return false;
    const auto suffix = name.substr(dot + 1U);
    for (unsigned i = 0; i < attn_core::ResidentPreparedGqaWeights::role_count; ++i) {
        const auto role = static_cast<MiniAttentionProjection>(i);
        if (compact_attention_projection(role, true) && suffix == mini_attention_projection_spec(role).tensor_suffix)
            return true;
    }
    return false;
}

}  // namespace

MiniResidentWeightPlan MiniResidentWeightPlan::make(const MiniTextWeights& weights, weight::RoleStorage storage,
                                                    weight::RowPitchRule rule, bool narrow_experts,
                                                    const weight::LowbitPack* pack, bool keep_bf16,
                                                    weight::microscaled::Nvfp4ScaleSearch narrow_policy, bool sp3_experts,
                                                    unsigned cold_layers,
                                                    std::span<const std::string> replaced,
                                                    const std::filesystem::path& affine_dir, bool keep_checkpoint_experts) {
    const bool affine_experts = !affine_dir.empty();
    if (static_cast<unsigned>(narrow_experts) + static_cast<unsigned>(sp3_experts) +
        static_cast<unsigned>(affine_experts) > 1U)
        throw std::invalid_argument("Inkling 2 Mini: select one expert repack");
    const auto stored = [](weight::FormatId format) {
        return format == weight::kBf16WeightStorage || format == weight::kQ8WeightStorage ||
               format == weight::kQ4G64WeightStorage || format == weight::kQ6G64WeightStorage ||
               format == weight::kSP4TWeightStorage;
    };
    if (!stored(storage.attention) || !stored(storage.head) || !stored(storage.gate))
        throw std::invalid_argument("invalid Inkling 2 Mini resident weight storage");
    if (!weight::valid_row_pitch_rule(rule)) throw std::invalid_argument("Inkling 2 Mini: invalid resident row pitch rule");
    const auto output_pitch = weight::pitched_row_bytes(kQueryWidth * sizeof(std::uint16_t), rule);
    MiniResidentWeightPlan plan;
    plan.storage_ = storage;
    plan.keep_bf16_ = keep_bf16 && (storage.attention != weight::kBf16WeightStorage || storage.head != weight::kBf16WeightStorage ||
                                    storage.gate != weight::kBf16WeightStorage);
    const auto schema = mini_text_tensor_schema();
    plan.narrow_experts_ = narrow_experts;
    plan.keep_checkpoint_experts_ = keep_checkpoint_experts && narrow_experts;
    if (narrow_experts && weight::microscaled::nvfp4_pack_identity(narrow_policy).empty())
        throw std::invalid_argument("invalid Inkling 2 Mini expert weight policy");
    plan.narrow_policy_ = narrow_policy;
    plan.sp3_experts_ = sp3_experts;
    if (cold_layers == 1U || cold_layers > kPhysicalLayers ||
        (cold_layers && (narrow_experts || sp3_experts || affine_experts)))
        throw std::invalid_argument("Inkling cold weights require at least two checkpoint-format expert layers");
    if (affine_experts) {
        plan.affine_banks_.resize(kPhysicalLayers);
        std::string revision;
        for (unsigned layer = 0; layer < kPhysicalLayers; ++layer)
            if (narrowed(layer))
                plan.affine_banks_[layer] = affine_bank(affine_dir / ("layer" + std::to_string(layer) + "-c1.safetensors"),
                                                       layer, revision);
    }
    std::map<std::string, unsigned, std::less<>> cold_tensors;
    std::array<std::vector<weight::ResidentSlicePlan::NamedTensor>, kPhysicalLayers> cold;
    for (unsigned layer = kPhysicalLayers - cold_layers; layer < kPhysicalLayers; ++layer)
        for (const auto projection : kProjections) {
            auto names = mini_expert_slab_names(layer, projection);
            cold_tensors.emplace(std::move(names.codes), layer);
            cold_tensors.emplace(std::move(names.block_scales), layer);
        }
    std::set<std::string, std::less<>> narrowed_tensors;
    if (narrow_experts || sp3_experts || affine_experts)
        for (unsigned layer = 0; layer < kPhysicalLayers; ++layer)
            if (plan.replaces_experts(layer))
                for (const auto projection : kProjections) {
                    const auto names = mini_expert_slab_names(layer, projection);
                    narrowed_tensors.emplace(names.codes);
                    narrowed_tensors.emplace(names.block_scales);
                }
    std::deque<std::string> copy_names;  // the plan copies names; these outlive make() only as long as needed
    std::vector<weight::ResidentSlicePlan::NamedTensor> tensors;
    tensors.reserve(schema.size());
    unsigned expected_prepacked = 0U;
    for (const auto& spec : schema) {
        if (!spec.resident || narrowed_tensors.contains(spec.name)) continue;
        const auto name = std::string_view(spec.name).substr(kMiniTextTensorPrefix.size());
        if (std::ranges::find(replaced, name) != replaced.end()) continue;
        if (const auto it = cold_tensors.find(spec.name); it != cold_tensors.end()) {
            cold[it->second].push_back({name, weights.find(spec.name)});
            continue;
        }
        // The output gate has no tagged role: it takes the policy's gate storage when one is named (else, as before, the
        // attention-only Q8_0 row's).
        const bool gate = storage.gate != weight::kBf16WeightStorage && is_attention_gate_tensor(name);
        const bool head = spec.load_matrix_role == weight::Role::head;
        const auto layer = head ? std::nullopt : layer_of(name);
        const auto role_storage = head ? storage.head
            : layer ? storage.attention_role(spec.load_matrix_role.value_or(weight::Role::auxiliary),
                                             is_full_attention(*layer), gate)
            : gate ? storage.gate : storage.attention;
        const bool compact = role_storage != weight::kBf16WeightStorage &&
            (spec.load_matrix_role || gate || (attention_only_q8(storage) && is_compact_q8_attention_tensor(name)));
        const auto pitch = !compact && spec.load_matrix_role == weight::Role::attention_o ? output_pitch : 0U;
        const auto* raw = weights.find(spec.name);
        std::optional<weight::Slice> prepacked;
        std::int32_t outer_exponent = 0;
        const bool packed_role = role_storage == weight::kQ4G64WeightStorage ||
                                 role_storage == weight::kQ6G64WeightStorage || role_storage == weight::kSP4TWeightStorage;
        if (pack && compact && raw && packed_role)
            ++expected_prepacked;
        if (pack && compact && raw && packed_role) {
            check(pack->find(spec.name, role_storage, *raw, prepacked, &outer_exponent));
            if (!prepacked && plan.keep_bf16_)
                throw std::runtime_error("measured pack lacks tensor " + spec.name);
            if (prepacked) ++plan.prepacked_;
        }
        if (compact && plan.keep_bf16_) {
            const auto bf16_pitch = spec.load_matrix_role == weight::Role::attention_o ? output_pitch : 0U;
            tensors.push_back({name, raw, std::nullopt, bf16_pitch, std::nullopt});
            tensors.push_back({copy_names.emplace_back(std::string(kMiniLowBitImage) + std::string(name)), raw,
                               role_storage, 0U, std::move(prepacked), outer_exponent});
            continue;
        }
        tensors.push_back({name, raw, compact ? std::optional(role_storage) : std::nullopt, pitch, std::move(prepacked),
                           outer_exponent});
    }
    if (pack) mini_require_calibrated_pack_matrix_count(plan.prepacked_, expected_prepacked);
    plan.slices_ = weight::ResidentSlicePlan::make(std::move(tensors), kAlignment);
    for (unsigned layer = kPhysicalLayers - cold_layers; layer < kPhysicalLayers; ++layer) {
        auto slices = weight::ResidentSlicePlan::make(std::move(cold[layer]), kAlignment);
        plan.cold_bytes_ = std::max(plan.cold_bytes_, slices.bytes());
        plan.cold_layers_[layer].emplace(std::move(slices));
    }
    for (unsigned layer = 0; layer < kPhysicalLayers; ++layer)
        for (unsigned i = 0; i < kProjections.size(); ++i)
            check(weights.expert_layer(layer, kProjections[i], plan.slabs_[layer][i]));
    if (narrow_experts || sp3_experts || affine_experts) {
        // NVFP4 bytes of each narrowed slab: codes then scales, each on the plan's alignment.
        const auto align = [](std::size_t bytes) { return (bytes + kAlignment - 1U) / kAlignment * kAlignment; };
        for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
            if (!plan.repacks_experts(layer)) continue;
            for (unsigned i = 0; i < kProjections.size(); ++i) {
                const auto& slab = plan.slabs_[layer][i];
                auto& range = plan.narrow_ranges_[layer][i];
                range.codes = plan.narrow_bytes_;
                if (sp3_experts) {
                    using moe_core::grouped_strixpack::Sp3Site;
                    plan.narrow_bytes_ += align(Sp3Site::make(slab).bytes);
                    continue;
                }
                if (affine_experts) {
                    const auto layout = plan.affine_layout(layer, kProjections[i]);
                    range.scales = range.codes + align(layout.code_bytes());
                    plan.narrow_bytes_ = range.scales + align(layout.aux_bytes());
                    continue;
                }
                const auto elements = slab.experts * slab.rows * slab.columns;
                range.scales = range.codes + align(elements / 2U);
                plan.narrow_bytes_ = range.scales + align(elements / weight::microscaled::kNvfp4BlockColumns);
            }
        }
    }
    return plan;
}

weight::microscaled::Affine4SlabLayout MiniResidentWeightPlan::affine_layout(unsigned physical,
                                                                           MiniExpertProjection projection) const {
    if (!affine_experts() || physical >= kPhysicalLayers || !narrowed(physical)) return {};
    const auto& source = expert_slab(physical, projection);
    return weight::microscaled::Affine4SlabLayout::make(source.experts, source.rows, source.columns, source.row_order);
}

weight::Status MiniResidentWeightPlan::stage_affine(unsigned physical, MiniExpertProjection projection,
                                                     weight::microscaled::Affine4Slab& slab) const {
    const auto layout = affine_layout(physical, projection);
    if (layout.experts == 0U) return {weight::Error::unsupported_shape, "no affine4 expert image for this layer"};
    const unsigned i = projection == MiniExpertProjection::gate_up ? 0U : 1U;
    return weight::microscaled::read_affine4_slab(layout, affine_banks_[physical][i], slab);
}

weight::Status MiniResidentWeightPlan::stage_narrow(unsigned physical, MiniExpertProjection projection,
                                                     weight::microscaled::Nvfp4Slab& slab, unsigned threads,
                                                     std::istream* cached, std::ostream* output,
                                                     weight::Digest256* fingerprint) const {
    namespace ms = weight::microscaled;
    if (!narrow_experts_ || physical >= kPhysicalLayers || !narrowed(physical))
        return {weight::Error::unsupported_shape, "no narrow expert image for this layer"};
    const auto& source = expert_slab(physical, projection);
    ms::Nvfp4SourceIdentity identity;
    if (cached || output || fingerprint) {
        if (const auto status = ms::nvfp4_source_identity(source, identity); !status) return status;
        if (cached && ms::read_nvfp4_slab(*cached, source, identity, narrow_policy_, slab)) {
            if (fingerprint) *fingerprint = ms::nvfp4_slab_fingerprint(source, identity, slab);
            return {weight::Error::ok, {}};
        }
    }
    ms::Nvfp4Slab packed;
    if (const auto status = ms::transcode_slab_to_nvfp4(source, packed, threads, narrow_policy_); !status)
        return status;
    if (output) {
        if (const auto status = ms::write_nvfp4_slab(*output, source, identity, packed); !status) return status;
    }
    if (fingerprint) *fingerprint = ms::nvfp4_slab_fingerprint(source, identity, packed);
    slab = std::move(packed);
    return {weight::Error::ok, {}};
}

weight::Status MiniResidentWeightPlan::stage_narrow_cached(unsigned physical, MiniExpertProjection projection,
                                                            weight::microscaled::Nvfp4Slab& slab,
                                                            const std::filesystem::path& directory,
                                                            bool require_cache) const {
    namespace ms = weight::microscaled;
    if (directory.empty()) return stage_narrow(physical, projection, slab);
    if (!narrow_experts_ || physical >= kPhysicalLayers || !narrowed(physical))
        return {weight::Error::unsupported_shape, "no narrow expert image for this layer"};
    const auto& source = expert_slab(physical, projection);
    const auto tag = projection == MiniExpertProjection::gate_up ? "gate-up" : "down";
    const auto name = ms::nvfp4_slab_cache_name(narrow_policy_, physical, tag);
    return ms::stage_cached_nvfp4_slab(source, narrow_policy_, directory / name, slab, require_cache);
}

MiniResidentWeights MiniResidentWeights::bind(const MiniResidentWeightPlan& plan,
                                              std::span<const std::uint8_t> storage,
                                              const MiniReadControllerBits& read_controller_bits,
                                              std::span<const std::uint8_t> cold_storage) {
    MiniResidentWeights bound(weight::ResidentSlices::bind(plan.slices_, storage));
    bound.narrow_ = plan.narrow_experts_;
    bound.sp3_ = plan.sp3_experts_;
    bound.affine_ = plan.affine_experts();
    bound.narrow_policy_ = plan.narrow_policy_;
    if (read_controller_bits)
        bound.certify_controller(read_controller_bits);
    const auto compact_name = [&](std::string_view name) {
        return plan.keep_bf16_ ? std::string(kMiniLowBitImage) + std::string(name) : std::string(name);
    };
    if (plan.storage_.head != weight::kBf16WeightStorage) bound.head_ = bound.slices_.matrix(compact_name("unembed.weight"));
    bound.compact_attention_ = plan.storage_.attention != weight::kBf16WeightStorage;
    bound.bf16_kept_ = plan.keep_bf16_;
    bound.experts_.resize(kPhysicalLayers * kExperts);
    for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
        if (bound.compact()) {
            auto& attention = bound.attention_[layer];
            const auto prefix = "layers." + std::to_string(layer) + ".";
            using Role = MiniAttentionProjection;
            for (unsigned i = 0; i < attention.matrix.size(); ++i) {
                const auto role = static_cast<Role>(i);
                if (!is_full_attention(layer) && (role == Role::key_taps || role == Role::value_taps)) continue;
                const auto name = prefix + std::string(mini_attention_projection_spec(role).tensor_suffix);
                if (compact_attention_projection(role, attention_only_q8(plan.storage_),
                                                 plan.storage_.gate != weight::kBf16WeightStorage) &&
                    plan.storage_.scope.covers(attention_weight_role(role), is_full_attention(layer)))
                    attention.matrix[i] = bound.slices_.matrix(compact_name(name));
                else
                    attention.matrix[i] = bound.bf16(name).data();
            }
            attention.query_gain = bound.bf16(prefix + "attn.q_l2_clip.scale").data();
            attention.relative_gain = bound.bf16(prefix + "attn.rel_l2_clip.scale").data();
        }
        if (plan.replaces_experts(layer)) continue;
        std::optional<weight::ResidentSlices> cold;
        if (const auto& slices = plan.cold_layer(layer); slices)
            cold.emplace(weight::ResidentSlices::bind(*slices, cold_storage));
        const auto& expert_slices = cold ? *cold : bound.slices_;
        for (unsigned i = 0; i < kProjections.size(); ++i) {
            const auto projection = kProjections[i];
            const auto names = mini_expert_slab_names(layer, projection);
            const auto codes = std::string_view(names.codes).substr(kMiniTextTensorPrefix.size());
            const auto scales = std::string_view(names.block_scales).substr(kMiniTextTensorPrefix.size());
            std::array<weight::microscaled::PackedMatrix, kExperts> matrices;
            check(expert_slices.bind_expert_slab(plan.slabs_[layer][i], codes, scales, matrices));
            for (unsigned expert = 0; expert < kExperts; ++expert) {
                auto& pair = bound.experts_[layer * kExperts + expert];
                (projection == MiniExpertProjection::gate_up ? pair.gate_up : pair.down) = matrices[expert];
            }
        }
    }
    if (plan.keep_checkpoint_experts_) bound.alternate_ = bound.experts_;
    return bound;
}

MiniAttentionCertificate certify_mini_attention(core::Bf16StagedScan& scan, const MiniStagedLookup& staged,
                                                const MiniStagedRead& read) {
    // No scan scratch: the empty (refusing) certificate, three planes; the checkpoint still loads.
    if (!scan.available()) return {};
    constexpr std::array roles{MiniAttentionProjection::query, MiniAttentionProjection::key,
                               MiniAttentionProjection::value, MiniAttentionProjection::key_taps,
                               MiniAttentionProjection::value_taps, MiniAttentionProjection::relative,
                               MiniAttentionProjection::relative_bias, MiniAttentionProjection::sink,
                               MiniAttentionProjection::output_gate, MiniAttentionProjection::output};
    MiniAttentionCertificate certificate;
    for (const auto& spec : mini_text_tensor_schema()) {
        const std::string_view name(spec.name);
        if (!spec.resident || name.find(".layers.") == std::string_view::npos) continue;
        // Every layer norm gain (attn_norm, q/k/v input norms, ...): a superset of the attention input gains.
        const bool gain = name.ends_with("norm.weight");
        const bool projection = std::ranges::any_of(roles, [&](MiniAttentionProjection role) {
            return name.ends_with(mini_attention_projection_spec(role).tensor_suffix);
        }) || name.ends_with("attn.k_sconv.weight") || name.ends_with("attn.v_sconv.weight");  // static channel taps
        if (!gain && !projection) continue;
        const auto tensor = staged(name.substr(kMiniTextTensorPrefix.size()));
        const float top = scan.magnitude_max(tensor.size(), [&](std::size_t offset, std::span<std::uint16_t> host) {
            read(tensor.subspan(offset, host.size()), host);
        });
        if (gain) certificate.add_gain(top);
        else certificate.add_projection(top);
    }
    return certificate;
}

void MiniResidentWeights::certify_attention(core::Bf16StagedScan& scan, const MiniStagedRead& read) {
    if (compact() && !bf16_bound()) return;
    attention_certificate_ = certify_mini_attention(scan, [this](std::string_view name) { return bf16(name); }, read);
}

void MiniResidentWeights::attach_narrow(unsigned physical, MiniExpertProjection projection,
                                        const weight::microscaled::Nvfp4Slab& slab, std::span<const std::uint8_t> codes,
                                        std::span<const std::uint8_t> scales) {
    if (!narrow_ || physical >= kPhysicalLayers || !MiniResidentWeightPlan::narrowed(physical) ||
        slab.policy != narrow_policy_)
        throw std::invalid_argument("Inkling 2 Mini: narrow expert slab for a layer the image does not narrow");
    std::array<weight::microscaled::PackedMatrix, kExperts> matrices;
    check(slab.bind_storage(codes, scales, matrices));
    for (unsigned expert = 0; expert < kExperts; ++expert) {
        auto& pair = (has_alternate_experts() ? alternate_ : experts_)[physical * kExperts + expert];
        (projection == MiniExpertProjection::gate_up ? pair.gate_up : pair.down) = matrices[expert];
    }
}

void MiniResidentWeights::attach_affine(unsigned physical, MiniExpertProjection projection,
                                        const weight::microscaled::Affine4SlabLayout& layout,
                                        std::span<const std::uint8_t> codes, std::span<const std::uint8_t> aux) {
    const auto shape = mini_expert_geometry(projection);
    if (!affine_ || physical >= kPhysicalLayers || !MiniResidentWeightPlan::narrowed(physical) ||
        layout.experts != kExperts || layout.rows != shape.outputs || layout.columns != shape.inputs ||
        layout.row_order != mini_expert_row_order(projection))
        throw std::invalid_argument("Inkling 2 Mini: incompatible affine4 expert slab");
    std::array<weight::microscaled::PackedMatrix, kExperts> matrices;
    check(layout.bind(codes, aux, matrices));
    for (unsigned expert = 0; expert < kExperts; ++expert) {
        auto& pair = experts_[physical * kExperts + expert];
        (projection == MiniExpertProjection::gate_up ? pair.gate_up : pair.down) = matrices[expert];
    }
}

void MiniResidentWeights::attach_sp3(unsigned physical, MiniExpertProjection projection,
                                     const moe_core::grouped_strixpack::Sp3Site& site,
                                     std::span<const std::int8_t> bases, std::span<const std::uint8_t> resident) {
    const bool gate_up = projection == MiniExpertProjection::gate_up;
    if (!sp3_ || physical >= kPhysicalLayers || site.experts != kExperts || bases.size() != site.experts ||
        resident.size() != site.bytes || site.rows != (gate_up ? 2U * kExpertWidth : kHiddenWidth) ||
        site.columns != (gate_up ? kHiddenWidth : kExpertWidth) || site.order != mini_expert_row_order(projection))
        throw std::invalid_argument("Inkling 2 Mini: invalid SP3 expert site");
    for (unsigned expert = 0; expert < kExperts; ++expert) {
        auto& pair = experts_[physical * kExperts + expert];
        (gate_up ? pair.gate_up : pair.down) =
            site.operand(resident.data() + expert * site.matrix_bytes, bases[expert]);
    }
}

MiniControllerCertificate read_mini_controller_certificate(const weight::ResidentSlices& slices,
                                                          const MiniReadControllerBits& read) {
    MiniControllerCertificate certificate;
    std::vector<std::uint16_t> host;
    for (const auto& spec : mini_text_tensor_schema()) {
        const std::string_view name(spec.name);
        if (name.find(".controllers.") == std::string_view::npos) continue;
        const bool down = name.ends_with("down_weight");
        if (!down && !name.ends_with("forget_weight") && !name.ends_with("gain_weight")) continue;
        const auto staged = slices.bf16(name.substr(kMiniTextTensorPrefix.size()));
        host.resize(staged.size());
        read(staged, host);
        if (down) certificate.add_down(host);
        else certificate.add_gate(host);
    }
    return certificate;
}

void MiniResidentWeights::certify_controller(const MiniReadControllerBits& read) {
    controller_certificate_ = read_mini_controller_certificate(slices_, read);
}

std::span<const std::uint16_t> MiniResidentWeights::bf16(std::string_view name) const {
    return slices_.bf16(name);
}

weight::ResidentBf16Rows MiniResidentWeights::bf16_rows(std::string_view name) const {
    return slices_.bf16_rows(name);
}

std::span<const float> MiniResidentWeights::f32(std::string_view name) const {
    return slices_.f32(name);
}

std::span<const MiniMoeExpert> MiniResidentWeights::experts(unsigned physical, bool alternate) const {
    if (physical >= kPhysicalLayers || experts_.empty())
        throw std::invalid_argument("Inkling 2 Mini: invalid resident layer");
    return std::span(alternate && has_alternate_experts() ? alternate_ : experts_).subspan(physical * kExperts, kExperts);
}

}  // namespace strix::inkling2
