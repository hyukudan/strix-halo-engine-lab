#include "strix/weight/dual_resident.hpp"

#include "strix/weight/registry.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace strix::weight {
namespace {

bool charge(std::uint64_t& total, std::uint64_t bytes) {
    if (bytes > std::numeric_limits<std::uint64_t>::max() - total) return false;
    total += bytes;
    return true;
}

bool same_tensor(const TensorBinding& a, const TensorBinding& b) {
    return a.tensor == b.tensor && a.role == b.role && a.expert_axis == b.expert_axis &&
           a.logical_shape.rank == b.logical_shape.rank && a.logical_shape.dims == b.logical_shape.dims;
}

// The resolver supplies two admitted plans. Do not select a different
// arithmetic or infer a conversion from the source storage here.
Status describe(const ResidentSpec& spec, const Hardware& hw, ResidentImage& image, DualResidentReceipt& pair) {
    const auto& w = spec.tensor.weight;
    const auto& c = spec.plan.selected;
    const auto& r = c.resources;
    if (c.backend != hw.backend) return {Error::unsupported_backend, "resident plan backend mismatch"};
    if ((hw.isa_mask & c.required_isa) != c.required_isa) return {Error::unavailable_isa, "resident plan ISA"};
    if (!c.kernel || c.image.name.empty() || !c.image.revision || c.arithmetic.name.empty() || !c.arithmetic.revision)
        return {Error::unsupported_arithmetic, "resident image needs a kernel, image and arithmetic identity"};
    if (c.strategy != Strategy::native && c.strategy != Strategy::converted)
        return {Error::unsupported_arithmetic, "resident plan requires a persistent image"};
    if (!r.image_bytes || r.image_bytes > SIZE_MAX ||
        (c.strategy == Strategy::native && r.image_bytes != w.payload.range.bytes))
        return {Error::malformed, "resident image byte count"};
    auto status = validate_binding(builtin_registry(), spec.tensor);
    if (!status) return status;
    if (!charge(pair.image_bytes, r.image_bytes) ||
        !charge(pair.workspace_bytes, std::max(spec.plan.workspace_bytes, r.workspace_bytes)))
        return {Error::memory_budget, "resident image or workspace size overflow"};
    // Native conversion copies only the payload. Pin and account for
    // sidecars individually. A converted image owns its complete layout.
    if (c.strategy == Strategy::native) {
        for (const auto& s : w.sidecars) {
            if (s.name.empty() || !s.data.range.bytes) return {Error::malformed, "empty resident sidecar"};
            if (!charge(pair.image_bytes, s.data.range.bytes))
                return {Error::memory_budget, "resident sidecar size overflow"};
            image.sidecars.push_back({s.name, s.scalar, s.shape, nullptr, s.data.range.bytes});
        }
    }
    image.kernel = c.kernel;
    image.implementation = c.implementation;
    image.exactness = c.exactness;
    image.qualification = spec.plan.qualification;
    image.bytes = r.image_bytes;
    return make_image_key(w, spec.plan, hw.arch, std::string(spec.kernel_abi), image.key);
}

Status pin(const ResidentSpec& spec, ResidentImage& image, ImageCache& cache,
           ExecutionContext& context, std::vector<ImageLease>& leases) {
    const auto& w = spec.tensor.weight;
    auto status = acquire_image(cache, image.key, spec.plan, w, context, leases.emplace_back());
    if (!status) return status;
    image.data = leases.back().data();
    for (std::size_t i = 0; i < image.sidecars.size(); ++i) {
        // Transfer opaque bytes under a distinct native-copy key. The
        // parent key and descriptor preserve the typed sidecar contract.
        auto& dst = image.sidecars[i];
        WeightView raw{};
        raw.tensor = w.tensor;
        raw.storage = {"typed.u8", 1};
        raw.shape = {{dst.bytes, 0, 0, 0}, 1};
        raw.payload = w.sidecars[i].data;
        Plan copy{};
        copy.selected.storage = raw.storage;
        copy.selected.image = {"resident.sidecar", 1};
        copy.selected.arithmetic = {"copy.bytes", 1};
        copy.selected.backend = context.backend;
        copy.selected.strategy = Strategy::native;
        copy.selected.resources.image_bytes = dst.bytes;
        ImageKey key{};
        status = make_image_key(raw, copy, image.key.arch, image.key.kernel_abi, key);
        if (!status) return status;
        status = acquire_image(cache, key, copy, raw, context, leases.emplace_back());
        if (!status) return status;
        dst.data = leases.back().data();
    }
    return {Error::ok, {}};
}

}  // namespace

Status DualResident::bind(const DualResidentPolicy& policy, const ResidentSpec& decode, const ResidentSpec& prefill,
                          const Hardware& hw, ExecutionContext& context, ImageCache& cache) {
    leases_.clear();
    if (!policy.enabled) return {Error::ok, {}};
    if (!policy.prefill_min_rows) return {Error::unsupported_shape, "missing prefill row threshold"};
    if (policy.fidelity_tag.empty()) return {Error::unqualified, "missing paired fidelity tag"};
    if (context.backend != hw.backend) return {Error::unsupported_backend, "hardware and stream backend differ"};
    if (decode.checkpoint == Digest256{} || !(decode.checkpoint == prefill.checkpoint))
        return {Error::stale_source, "paired checkpoint identity missing or inconsistent"};
    if (!same_tensor(decode.tensor.binding, prefill.tensor.binding))
        return {Error::malformed, "resident tensor, role, shape or expert axis differs"};
    DualResidentReceipt pair{};
    pair.policy = policy;
    pair.checkpoint = decode.checkpoint;
    pair.tensor = decode.tensor.binding.tensor;
    pair.role = decode.tensor.binding.role;
    pair.free_bytes = hw.free_bytes;
    pair.cache_budget_bytes = hw.cache_budget_bytes;
    auto status = describe(decode, hw, pair.decode, pair);
    if (!status) return status;
    status = describe(prefill, hw, pair.prefill, pair);
    if (!status) return status;
    if (pair.decode.key == pair.prefill.key) return {Error::malformed, "duplicate resident image"};
    // Assume overlapping conversion lifetimes. The shared cache separately
    // enforces aggregate reservations across tensors and concurrent builds.
    if (policy.reserve_bytes > hw.free_bytes) return {Error::memory_budget, "reserve exceeds free memory"};
    const auto limit = std::min(hw.cache_budget_bytes, hw.free_bytes - policy.reserve_bytes);
    if (pair.image_bytes > limit || pair.workspace_bytes > limit - pair.image_bytes)
        return {Error::memory_budget, "resident pair exceeds free memory or cache budget"};
    // Scan both sources before allocating either, including H64 tile tags.
    for (const auto* spec : {&decode, &prefill}) {
        status = validate_weight(spec->tensor.weight);
        if (!status) return status;
    }
    std::vector<ImageLease> leases;
    status = pin(decode, pair.decode, cache, context, leases);
    if (!status) return status;
    status = pin(prefill, pair.prefill, cache, context, leases);
    if (!status) return status;
    receipt_ = std::move(pair);
    context_ = context;
    leases_ = std::move(leases);
    return {Error::ok, {}};
}

const ResidentImage* DualResident::select(exec::Phase phase, std::uint64_t rows,
                                          const ExecutionContext& context) const noexcept {
    if (leases_.empty() || !rows || context.backend != context_.backend ||
        context.device_index != context_.device_index || context.stream != context_.stream ||
        context.callbacks != context_.callbacks) return nullptr;
    switch (phase) {
    case exec::Phase::prefill:
        return rows >= receipt_.policy.prefill_min_rows ? &receipt_.prefill : &receipt_.decode;
    case exec::Phase::decode:
    case exec::Phase::verify:
    case exec::Phase::draft:
        return &receipt_.decode;
    default:
        return nullptr;
    }
}

}  // namespace strix::weight
