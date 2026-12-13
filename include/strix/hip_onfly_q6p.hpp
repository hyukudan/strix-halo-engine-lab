#pragma once
// FAST decode dense weights: load-time Q6P32 copies (core/q6p_onfly.hpp, the 6-bit trait of the onfly weight family)
// of Q8_0 dense tensors, registered in the shared q6p registry so the existing Q6P32 rows <= 8 kernels read them
// (strix/q6p_registry.hpp). Prefill keeps the Q8_0 original. Model-agnostic: the family passes its tensor selection
// as data (qwen_onfly_q6p_candidate below); the census and the loader use the same selection.
#include "strix/mapped_model_file.hpp"
#include "strix/model_manifest.hpp"
#include "strix/model_runtime_binding.hpp"
#include "strix/onfly_i4.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/uma_owner_inventory.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix {

using OnflyQ6pSelect = bool (*)(const ManifestTensor&) noexcept;
// Rounding rule of the copies (core/q6p_onfly.hpp Q6Weight): wsq_v1 = w^2-weighted search (row value 1),
// mse_v2 = uniform-weight search over the wider clip grid (row value 2, dense roles only, head stays Q8_0).
enum class OnflyQ6pRule : unsigned { wsq_v1, mse_v2 };

// Tier admission of the decode Q6P32 copies (lossy, bit-changing). Only a lossy tier (FAST, TURBO) runs them; a request
// under EXACT or quality refuses the run (identity rule of engine_profile.hpp: nothing declines silently). Off when the
// registry switch is off or a dense Q6P32 pack already supplies the copies.
enum class OnflyQ6pAdmission : unsigned { off, on, refused };
inline OnflyQ6pAdmission admit_onfly_q6p(bool requested, bool lossy_tier, bool registry_enabled, bool dense_pack) noexcept {
    if (!requested || !registry_enabled || dense_pack) return OnflyQ6pAdmission::off;
    return lossy_tier ? OnflyQ6pAdmission::on : OnflyQ6pAdmission::refused;
}

// A Q8_0 matrix the Q6P32 layout can hold (K % 32 == 0, row bytes in 32 bits as q6p_pack.cpp requires).
inline bool onfly_q6p_shape(const ManifestTensor& t) noexcept {
    if (t.ggml_type != 8U || t.dimensions.size() != 2U) return false;
    const auto k = t.dimensions[0], n = t.dimensions[1];
    return k && n && k % 32U == 0U && n <= UINT32_MAX && k <= UINT32_MAX && t.byte_size == n * (k / 32U) * 34U &&
        q6p::q6p32_bytes(n, k) < (1ULL << 32U);
}
// Qwen3.x MoE decode dense roles: the onfly groups (GDN in/out, QSA q/k/v/o, shared expert) and the LM head.
// HC (hyper-connection) tensors stay Q8_0 (the measured V1HC set excludes them).
inline bool qwen_onfly_q6p_candidate(const ManifestTensor& t) noexcept {
    return onfly_q6p_shape(t) && (onfly_i4::classify(t.name) != 0U || t.name == "output.weight");
}
// The same dense roles without the head: a q4_g64 head copy (TURBO head_q4) is looked up first by every head launch
// that would read a Q6P32 head, so a Q6P32 head copy beside it is never read.
inline bool qwen_onfly_q6p_dense_candidate(const ManifestTensor& t) noexcept {
    return onfly_q6p_shape(t) && onfly_i4::classify(t.name) != 0U;
}

struct OnflyQ6pPlan {
    std::uint64_t tensors = 0, source_bytes = 0, device_bytes = 0, setup_host_bytes = 0;
};
// Preserve the admitted host staging budget (one Q8_0 tensor plus its Q6P32 copy).
// Conversion now uses only chunk scratch and the packed rows. No capacity credit is assumed.
inline OnflyQ6pPlan plan_onfly_q6p(const ModelManifest& manifest, OnflyQ6pSelect select) noexcept {
    OnflyQ6pPlan plan;
    if (!select) return plan;
    for (const auto& t : manifest.tensors) {
        if (!select(t) || !onfly_q6p_shape(t)) continue;
        const auto copy = q6p::q6p32_bytes(t.dimensions[1], t.dimensions[0]);
        ++plan.tensors;
        plan.source_bytes += t.byte_size;
        plan.device_bytes += copy;
        plan.setup_host_bytes = std::max<std::uint64_t>(plan.setup_host_bytes, t.byte_size + copy);
    }
    return plan;
}

// Owns only the copies it made; registration is retired before the device backing is freed.
class HipOnflyQ6p {
public:
    struct Copy {
        const void* original = nullptr;
        void* device = nullptr;
        std::uint64_t bytes = 0, lease = 0;
    };
    std::vector<Copy> copies;
    std::uint64_t source_bytes = 0, copy_bytes = 0, blocks = 0, verbatim_blocks = 0, skipped = 0;
    double convert_seconds = 0.0;
    OnflyQ6pRule rule = OnflyQ6pRule::wsq_v1;
    HipOnflyQ6p() = default;
    HipOnflyQ6p(const HipOnflyQ6p&) = delete;
    HipOnflyQ6p& operator=(const HipOnflyQ6p&) = delete;
    ~HipOnflyQ6p();
    [[nodiscard]] bool active() const noexcept { return !copies.empty(); }
    [[nodiscard]] UmaOwnerInventory owner_inventory(std::shared_ptr<const HipOnflyQ6p> owner) const;
    [[nodiscard]] std::string receipt_json() const;
};
// select == nullptr: nothing is converted (the lever is off). A tensor that already has a Q6P32 copy is skipped.
[[nodiscard]] std::shared_ptr<const HipOnflyQ6p> load_hip_onfly_q6p(
    const MappedModelFile&, const ModelManifest&, const ModelRuntimeBinding&, OnflyQ6pSelect select,
    OnflyQ6pRule rule = OnflyQ6pRule::wsq_v1);

}  // namespace strix
