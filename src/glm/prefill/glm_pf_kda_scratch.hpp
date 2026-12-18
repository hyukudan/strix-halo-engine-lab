#pragma once
// KDA prefill scratch of the chunked prefill path (GlmPfPath): one host description shared by the memory planner
// (device_bytes / prefill_budget) and the constructor, so the bytes admitted are the bytes allocated.
//
// - Prep scratch [R][H][4][128] (q, k, v, g) + beta [R][H]: written by kda_prep_rows_kernel and read by scan v1 / v3 /
//   v5. Scan v6 (the default) fuses the prep into its batch fill and reads neither, so the path sized for v6 owns none.
//   The scan version is resolved before the path is built (STRIX_GLM_PF_KDA_SCAN, or set_kda_scan_version of a gate);
//   a later switch to a version that needs the scratch is refused by kda_prefill, never run on a null buffer.
// - Contiguous projection staging (q / k / v [R][C] each, the STRIX_GLM_PF_KDA_PACK=1 / non-exact form): no buffer of
//   its own. It borrows f, g and y1 of the same call, which are written only after pack_qkv consumed the staging on
//   the same stream (the f_b / g_b projections and the scan read-out), so the strided default and the pack form both
//   run with no staging allocation. Same kernels, same operands, same bits; only the addresses differ.

#include "strix/model_data/glm_5_3_flash.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace strix::glm::pf {

inline constexpr unsigned kKdaScanFusedPrep = 6U;  // scan version whose batch fill computes the prep in registers

[[nodiscard]] constexpr bool kda_scan_needs_prep_scratch(unsigned scan_version) noexcept {
    return scan_version != kKdaScanFusedPrep;
}

struct KdaScratchPlan {
    unsigned scan_version = kKdaScanFusedPrep;
    std::uint64_t prep_floats = 0;  // [R][H][4][128]; 0 when the scan fuses the prep
    std::uint64_t beta_floats = 0;  // [R][H]; 0 when the scan fuses the prep
    // Bytes the prefill path no longer allocates against the incumbent layout (prep + beta when fused, and the three
    // contiguous staging blocks [R][C] that now borrow f / g / y1). Receipt and test arithmetic only.
    std::uint64_t saved_bytes = 0;

    [[nodiscard]] bool prep_scratch() const noexcept { return prep_floats != 0; }
    [[nodiscard]] std::uint64_t bytes() const noexcept { return (prep_floats + beta_floats) * sizeof(float); }
    // True when a call at `scan_version` can run on the buffers of this plan.
    [[nodiscard]] bool admits(unsigned version) const noexcept {
        return !kda_scan_needs_prep_scratch(version) || prep_scratch();
    }
};

[[nodiscard]] inline KdaScratchPlan kda_scratch_plan(unsigned rows, unsigned kda_heads, unsigned scan_version) {
    KdaScratchPlan p;
    p.scan_version = scan_version;
    const std::uint64_t R = rows, H = kda_heads, D = static_cast<std::uint64_t>(::strix::model_data::glm_5_3_flash::attention::kda::head_dim);
    const std::uint64_t prep = R * H * 4U * D, beta = R * H, staging = 3U * R * H * D;
    if (kda_scan_needs_prep_scratch(scan_version)) {
        p.prep_floats = prep;
        p.beta_floats = beta;
        p.saved_bytes = staging * sizeof(float);
    } else {
        p.saved_bytes = (prep + beta + staging) * sizeof(float);
    }
    return p;
}

// The refusal a late scan switch meets on a path sized for the fused scan (kda_prefill, before any launch).
inline void check_kda_scratch(const KdaScratchPlan& plan, unsigned scan_version) {
    if (!plan.admits(scan_version))
        throw std::logic_error("glm pf kda: scan v" + std::to_string(scan_version) +
                               " needs the prep scratch, but this prefill path was sized for scan v" +
                               std::to_string(plan.scan_version) +
                               " (fused prep, no scratch); select STRIX_GLM_PF_KDA_SCAN before the prefill path is installed");
}

}  // namespace strix::glm::pf
