#include "strix/hip_check.hpp"
#include "strix/hip_qwen_router_bf16.hpp"
#include "strix/qwen_router_bf16.hpp"
#include "strix/q6p_registry.hpp"
#include "moe_core/shared_router_gate.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <stdexcept>
#include <string>

namespace strix {
namespace {
using strix::hip_check;

const ManifestTensor* shared_gate_for(const ModelManifest& manifest, const ManifestTensor& router) {
    return qwen_shared_router_gate_for(manifest, router);  // one predicate with the host planner
}

const void* mapped_tensor(const MappedModelFile& mapped, const ManifestTensor& tensor) {
    if (tensor.absolute_offset > mapped.bytes() || tensor.byte_size > mapped.bytes() - tensor.absolute_offset)
        throw std::invalid_argument("router gate source exceeds mapping");
    return reinterpret_cast<const void*>(mapped.base_address() + tensor.absolute_offset);
}

void copy_shared_gate_rows(HipQwenRouterBf16& owner, const MappedModelFile& mapped,
    const ModelManifest& manifest, const ModelRuntimeBinding& binding) {
    owner.shared_gate_copies.reserve(manifest.tensors.size());
    for (std::size_t i = 0; i < manifest.tensors.size(); ++i) {
        const auto& router = manifest.tensors[i];
        const auto* gate = shared_gate_for(manifest, router);
        if (!gate) continue;
        const auto* runtime = find_runtime_tensor_binding(binding, static_cast<std::uint32_t>(i));
        if (!runtime || !runtime_tensor_gpu_visible(runtime->storage) || !runtime->address ||
            runtime->bytes < router.byte_size) continue;
        const auto* original = reinterpret_cast<const void*>(runtime->address);
        // The gate row only: the router keeps its selected coefficient storage.
        const auto layout = moe_core::SharedRouterGateLayout::make(router.dimensions[0]);
        if (!layout.bytes || layout.bytes != gate->byte_size)
            throw std::logic_error("router shared gate row size differs from its descriptor");
        void* device = nullptr;
        hip_check(hipMalloc(&device, layout.bytes), "router shared gate row allocation");
        owner.shared_gate_copies.push_back({original, device, layout.bytes, next_uma_owner_view_identity()});
        hip_check(hipMemcpy(device, mapped_tensor(mapped, *gate), gate->byte_size, hipMemcpyHostToDevice),
            "router shared gate row copy");
    }
}
}
std::shared_ptr<moe_core::SharedRouterGateBinding> make_hip_shared_router_gate_binding() {
    return std::make_shared<moe_core::SharedRouterGateBinding>();
}
bool bind_hip_shared_router_gate(const std::shared_ptr<moe_core::SharedRouterGateBinding>& binding,
    const std::shared_ptr<const HipQwenRouterBf16>& owner) {
    if (!binding || !owner || owner->shared_gate_copies.empty()) return false;
    std::vector<moe_core::SharedRouterGateBinding::Row> rows;
    rows.reserve(owner->shared_gate_copies.size());
    for (const auto& c : owner->shared_gate_copies)
        rows.push_back({c.original, static_cast<const float*>(c.device), static_cast<std::uint32_t>(c.bytes / sizeof(float))});
    if (!binding->publish(owner, std::move(rows)))
        throw std::logic_error("router shared gate rows: the launchers' binding is already published or a router repeats");
    return true;
}

std::uint64_t hip_shared_router_gate_reservation(const ModelManifest& manifest) {
    std::uint64_t bytes = 0;
    for (const auto& router : manifest.tensors) if (shared_gate_for(manifest, router)) {
        const auto layout = moe_core::SharedRouterGateLayout::make(router.dimensions[0]);
        if (!layout.bytes || layout.bytes > UINT64_MAX - bytes)
            throw std::overflow_error("router shared gate pack reservation overflow");
        bytes += layout.bytes;
    }
    return bytes;
}

HipQwenRouterBf16::~HipQwenRouterBf16() {
    // No index to leave: a binding holds this owner alive, so its rows outlive every launcher that reads them.
    for (const auto& c : shared_gate_copies) (void)hipFree(c.device);
    for (const auto& c : copies) {
        q6p::unregister_tensor(c.original, static_cast<const unsigned char*>(c.device));
        (void)hipFree(c.device);
    }
}
UmaOwnerInventory HipQwenRouterBf16::owner_inventory(std::shared_ptr<const HipQwenRouterBf16> owner) const {
    if (owner.get() != this) throw std::invalid_argument("router BF16 inventory requires its actual owner");
    std::vector<UmaOwnerView> views;
    const auto add = [&](const Copy& c, const char* category) {
        UmaOwnerView view;
        view.view_identity = next_uma_owner_view_identity();
        view.backing = {0x5157524246313631ULL, c.lease, 1U};
        view.category = category;
        view.allocation_bytes = view.view_bytes = c.bytes;
        view.allocation_pin = owner;
        view.address_space = UmaAddressSpace::device;
        view.address = reinterpret_cast<std::uintptr_t>(c.device);
        views.push_back(std::move(view));
    };
    for (const auto& c : copies) add(c, "qwen_router_bf16");
    for (const auto& c : shared_gate_copies) add(c, "qwen_router_shared_gate");
    return build_uma_owner_inventory(views);
}
std::shared_ptr<const HipQwenRouterBf16> load_hip_qwen_router_bf16(const MappedModelFile& mapped,
    const ModelManifest& manifest, const ModelRuntimeBinding& binding, bool enabled, bool shared_gate) {
    auto owner = std::make_shared<HipQwenRouterBf16>();
    const bool router_bf16 = enabled && q6p::kernels_enabled();
    if (!router_bf16 && !shared_gate) return owner;
    if (binding.tensors.size() != manifest.tensors.size() || binding.manifest_layout_identity != manifest.layout_identity)
        throw std::invalid_argument("router BF16 binding differs from manifest");
    mapped.validate_unchanged();
    owner->copies.reserve(manifest.tensors.size());
    std::array<std::uint16_t, qwen_router_bf16_staging_bytes / 2U> staging;
    for (std::size_t i = 0; router_bf16 && i < manifest.tensors.size(); ++i) {
        const auto& t = manifest.tensors[i];
        if (!qwen_router_bf16_candidate(t)) continue;
        if (t.absolute_offset > mapped.bytes() || t.byte_size > mapped.bytes() - t.absolute_offset)
            throw std::invalid_argument("router BF16 source exceeds mapping");
        const auto* runtime = find_runtime_tensor_binding(binding, static_cast<std::uint32_t>(i));
        if (!runtime || !runtime->address || runtime->bytes < t.byte_size)
            throw std::invalid_argument("router BF16 target binding is incomplete");
        const auto* original = reinterpret_cast<const void*>(runtime->address);
        const auto* source = reinterpret_cast<const std::byte*>(mapped.base_address() + t.absolute_offset);
        // Check the WHOLE immutable F32 tensor before allocation/registration.
        if (!router_bf16_exact({source, static_cast<std::size_t>(t.byte_size)})) { ++owner->skipped; continue; }
        if (const auto* existing = q6p::find(original)) {
            if (existing->kind != q6p::Kind::bf16 || existing->rows != t.dimensions[1] || existing->cols != t.dimensions[0])
                throw std::invalid_argument("router BF16 registry shape differs from target");
            ++owner->reused;
            continue;
        }
        void* device = nullptr;
        const auto bytes = t.byte_size / 2U;
        hip_check(hipMalloc(&device, bytes), "router BF16 allocation");
        owner->copies.push_back({original, device, bytes, next_uma_owner_view_identity()});
        for (std::uint64_t offset = 0; offset < bytes; ) {
            const auto count = std::min<std::uint64_t>(staging.size(), (bytes - offset) / 2U);
            weight::copy_bf16_storage({source + offset * 2U, static_cast<std::size_t>(count * 4U)},
                                      std::span(staging).first(static_cast<std::size_t>(count)));
            hip_check(hipMemcpy(static_cast<unsigned char*>(device) + offset, staging.data(), count * 2U,
                hipMemcpyHostToDevice), "router BF16 upload");
            offset += count * 2U;
        }
        q6p::register_tensor(original, {static_cast<const unsigned char*>(device),
            static_cast<std::uint32_t>(t.dimensions[1]), static_cast<std::uint32_t>(t.dimensions[0]), q6p::Kind::bf16});
        owner->bytes += bytes;
    }
    if (shared_gate) copy_shared_gate_rows(*owner, mapped, manifest, binding);
    mapped.validate_unchanged();
    return owner;
}
} // namespace strix
