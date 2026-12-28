#include "schema.hpp"
#include "strix/moe/h32.hpp"
#include "strix/qwen/q8_planes4.hpp"
#include "strix/cuda/dense_kernel_ids.hpp"
#include "strix/hip_indexed_attention_launcher.hpp"
#include "strix/qwen/qsa_output_weight_plan.hpp"
#include "strix/weight/registry.hpp"
#include <algorithm>
#include <iterator>
#include <utility>

namespace strix::weight {
namespace {
constexpr auto qsa_output_suffix = detail::attention_output_suffix;
}

Status bind_qwen(const TensorIndex& index,WeightMap& out,bool prepare_q8_planes4) {
    static constexpr FormatId linear[] = {{"plain.f32",1},{"plain.f16",1},{"plain.bf16",1},{"gguf.q4_0",1},{"gguf.q5_0",1},{"gguf.q5_1",1},{"gguf.q8_0",1},{"gguf.q2_k",1},{"gguf.q3_k",1},{"gguf.q4_k",1},{"gguf.q5_k",1},{"gguf.q6_k",1},{"gguf.iq2_xxs",1},{"gguf.iq4_nl",1},{"gguf.iq4_xs",1},{"gguf.iq2_s",1},{"gguf.iq3_xxs",1},{"gguf.iq3_s",1},{"gguf.q2_0.strix",1}};
    static constexpr FormatId auxiliary[] = {{"plain.f32",1}};
    static constexpr auto roles = detail::join_roles(std::to_array<detail::RolePattern>({
        {".ssm_a", Role::auxiliary, true, true}, {".ssm_d", Role::auxiliary, true, true}
    }), detail::language_roles);
    for (const auto& tensor : index.tensors) {
        if (tensor.wire_type == gguf::type_strix_q8_0_planes4) {
            if (!prepare_q8_planes4 || tensor.shape.rank != 2 || !qwen::q8_planes4::gdn_tensor(tensor.name))
                return {Error::unsupported_role, "Q8 planes4 requires an admitted GDN matrix and a preparation owner"};
        }
        if (tensor.wire_type != moe_core::h32::gguf_type) continue;
        if (tensor.shape.rank != 3 ||
            !(tensor.name.ends_with(".ffn_gate_exps.weight") || tensor.name.ends_with(".ffn_up_exps.weight") ||
              tensor.name.ends_with(".ffn_down_exps.weight")))
            return {Error::unsupported_role, "H32 IQ4_NL requires a routed expert tensor"};
    }
    auto native_linear=std::vector<FormatId>(std::begin(linear),std::end(linear));
    native_linear.push_back({"nvidia.nvfp4",1});
    native_linear.push_back({"gguf.h32_iq4_nl.strix",1});
    if (prepare_q8_planes4) native_linear.push_back(kQ8Planes4WeightStorage);
    return detail::bind_model(index, {.family = "qwen", .linear = native_linear,
        .plain = linear, .roles = roles, .lookup = auxiliary}, out);
}

namespace {

constexpr FormatId q8_0{"gguf.q8_0", 1};

using HipOutputKernel = HipIndexedAttentionOutputKernel;

constexpr Candidate qsa_output_candidate(KernelId kernel, Backend backend, ArithmeticId arithmetic) {
    Candidate candidate{};
    candidate.kernel = kernel;
    candidate.storage = q8_0;
    candidate.arithmetic = arithmetic;
    candidate.image = {"image.raw", 1};
    candidate.backend = backend;
    candidate.strategy = Strategy::native;
    candidate.exactness = Exactness::legacy_bitwise;
    candidate.cost.packed_bytes_per_weight = candidate.cost.image_bytes_per_weight = {34, 32};
    return candidate;
}

constexpr Candidate qsa_output_candidates[] = {
    qsa_output_candidate(static_cast<KernelId>(HipOutputKernel::tree), Backend::hip, {"hip-qwen-qsa-output-tree", 1}),
    qsa_output_candidate(static_cast<KernelId>(HipOutputKernel::wave8), Backend::hip, {"hip-qwen-qsa-output-tree", 1}),
    qsa_output_candidate(static_cast<KernelId>(HipOutputKernel::dense_a8), Backend::hip, {"hip-qwen-dense-a8-q80", 1}),
    qsa_output_candidate(cuda::kDenseA8ImmaKernel, Backend::cuda, {"cuda-qwen-imma-four-chain", 1}),
};

bool is_qsa_output(std::string_view name) {
    constexpr std::string_view prefix = "blk.";
    if (!name.starts_with(prefix) || !name.ends_with(qsa_output_suffix) || name.size() <= prefix.size() + qsa_output_suffix.size())
        return false;
    name.remove_prefix(prefix.size());
    name.remove_suffix(qsa_output_suffix.size());
    return name.find_first_not_of("0123456789") == std::string_view::npos;
}

} // namespace

KernelId hip_qwen_qsa_output_kernel(bool dense_a8, bool wave8) {
    if (dense_a8) return static_cast<KernelId>(HipOutputKernel::dense_a8);
    return static_cast<KernelId>(wave8 ? HipOutputKernel::wave8 : HipOutputKernel::tree);
}

Status resolve_qwen_qsa_output(const WeightMapEntry& entry, Backend backend, KernelId incumbent,
                              TensorLaunchPlan& out) {
    if (entry.binding.role != Role::attention_o)
        return {Error::unsupported_role, "QSA output plan requires an attention output projection"};
    const auto& shape = entry.weight.shape;
    if (shape.rank != 2 || (backend == Backend::cuda && shape.dims[1] % 64U != 0))
        return {Error::unsupported_shape, "QSA output plan requires packed matrix rows (K multiple of 64 on CUDA)"};

    const auto* candidate = std::find_if(std::begin(qsa_output_candidates), std::end(qsa_output_candidates),
                                        [incumbent](const Candidate& option) { return option.kernel == incumbent; });
    if (candidate == std::end(qsa_output_candidates))
        return {Error::unsupported_backend, "QSA output incumbent has no backend registration"};
    ResolveRequest request{};
    request.tensor = &entry;
    request.hardware.backend = backend;
    request.workload = {1, shape.dims[0], shape.dims[1], 0, 0, {}, 1, false, false};
    request.required_arithmetic = candidate->arithmetic;
    request.maximum_permission = Exactness::legacy_bitwise;
    request.incumbent = incumbent;
    Plan launch{};
    auto status = resolve(builtin_registry(), request, qsa_output_candidates, {}, launch);
    if (status) out = {std::move(launch), entry.weight.payload.range, entry.weight.geometry};
    return status;
}

Status resolve_qwen_qsa_outputs(const TensorIndex& index, const WeightMap& admitted, Backend backend,
                               KernelId incumbent, TensorLaunchPlans& out) {
    TensorLaunchPlans plans;
    for (const auto& raw : index.tensors) {
        if (raw.wire_type != 8U || !is_qsa_output(raw.name)) continue;
        const auto entry = std::find_if(admitted.begin(), admitted.end(), [&](const WeightMapEntry& weight) {
            return weight.binding.tensor == raw.id;
        });
        if (entry == admitted.end()) return {Error::malformed, raw.name + ": missing admitted weight"};
        TensorLaunchPlan plan{};
        auto status = resolve_qwen_qsa_output(*entry, backend, incumbent, plan);
        if (!status) return {status.code, raw.name + ": " + status.detail};
        if (!plans.emplace(raw.name, std::move(plan)).second)
            return {Error::malformed, raw.name + ": duplicate QSA output weight"};
    }
    out = std::move(plans);
    return {Error::ok, {}};
}
}
