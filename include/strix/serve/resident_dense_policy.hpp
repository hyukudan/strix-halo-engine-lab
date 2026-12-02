#pragma once

#include "strix/engine_profile.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/cohort_limits.hpp"
#include "strix/profile/all_on_tier.hpp"
#include "strix/serve/controller_fusion.hpp"
#include "strix/serve/resident_append_kind.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <string_view>

namespace strix::serve {

enum class ResidentDenseRows { automatic, packed, tensor, packed_window };
enum class ResidentCudaDenseBand { off, all, rows32, rows33_to64, wide, automatic };
enum class ResidentCudaRouterBand { inherit, off, all, rows32, rows33_to64 };
enum class ResidentCompactWeights { incumbent, all, sp4_dense };

// The singleton keeps its qualified attention and head arm. A cohort binds
// only SP4 dense projections, with the BF16 head and prompt image.
struct ResidentSp4CohortPolicy {
    static constexpr unsigned max_lanes = 64U;
    bool batched = false;

    template <class Eligible>
    [[nodiscard]] constexpr ResidentCompactWeights select(unsigned live_lanes, std::uint64_t positions,
        std::uint64_t min_positions, std::uint64_t max_positions, const Eligible& eligible) const {
        if (live_lanes == 1U)
            return eligible(positions) ? ResidentCompactWeights::all : ResidentCompactWeights::incumbent;
        if (batched && live_lanes >= 2U && live_lanes <= max_lanes &&
            min_positions != 0U && max_positions >= min_positions &&
            eligible(min_positions) && (max_positions == min_positions || eligible(max_positions)))
            return ResidentCompactWeights::sp4_dense;
        return ResidentCompactWeights::incumbent;
    }
};

[[nodiscard]] constexpr ResidentCompactWeights resident_compact_weight_pass(
    bool compact, bool bf16, ResidentCompactWeights request, bool fixed_decode,
    ResidentAppendKind kind, unsigned rows, unsigned cohort_rows, unsigned legacy_max_rows) noexcept {
    using Format = ResidentCompactWeights;
    if (fixed_decode) return kind == ResidentAppendKind::prefill ? Format::incumbent : Format::all;
    if (!compact || request == Format::incumbent) return Format::incumbent;
    if (request == Format::sp4_dense)
        return rows != 0U && kind != ResidentAppendKind::prefill ? request : Format::incumbent;
    if (!bf16) return Format::all;
    const bool narrow = rows >= 1U && rows <= legacy_max_rows;
    const bool admitted = cohort_rows != 0U ? narrow && cohort_rows <= legacy_max_rows :
        kind == ResidentAppendKind::verify || (kind == ResidentAppendKind::decode && narrow);
    return admitted ? Format::all : Format::incumbent;
}

[[nodiscard]] inline bool resident_block_verify_dense_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_BLOCK_VERIFY_DENSE", true, EnvFlagMatch::exact);
    return enabled;
}

struct ResidentDensePolicy {
    static constexpr unsigned short_rows = 32U;
    static constexpr unsigned narrow_candidate_rows = 64U;
    static constexpr unsigned wide_rows = exec::kCohortTableMaxRows;
    static constexpr auto cuda_candidate_control = "STRIX_SERVE_WIDE_DENSE_GEMM";
    static constexpr auto candidate_control = "STRIX_SERVE_WIDE_DENSE_GEMM_CANDIDATE";
    static constexpr auto cuda_candidate_identity = "resident-wide-dense-gemm-candidate@4";
    static constexpr auto candidate_identity = "resident-wide-dense-gemm-candidate@1";

    static constexpr auto cuda_router_control = "STRIX_SERVE_CUDA_ROUTER_MMA";
    static constexpr auto cuda_router_identity = "resident-cuda-router-bf16-mma3@1";

    bool candidate = false;
    ResidentCudaDenseBand cuda_band = ResidentCudaDenseBand::off;
    bool hip = false;
    std::span<const profile::DecodeWidthBand> cuda_receipts{};
    std::string_view receipt_device{};
    ResidentCudaRouterBand cuda_router = ResidentCudaRouterBand::off;
    ResidentCudaControllerBand cuda_controller = ResidentCudaControllerBand::off;

    [[nodiscard]] static constexpr ResidentDensePolicy resolve(profile::all_on::Tier tier, bool hip,
                                                               bool cuda_requested, bool candidate_requested,
                                                               ResidentCudaDenseBand band = ResidentCudaDenseBand::all,
                                                               std::span<const profile::DecodeWidthBand> receipts = {},
                                                               std::string_view device = {}) {
        return resolve(tier, hip, cuda_requested, candidate_requested, band, ResidentCudaRouterBand::inherit,
                       ResidentCudaControllerBand::off, receipts, device);
    }

    // Explicit CUDA router / controller bands (rt_ctrl); the band overload above inherits the router from the
    // candidate request and leaves the controller off.
    [[nodiscard]] static constexpr ResidentDensePolicy resolve(profile::all_on::Tier tier, bool hip,
                                                               bool cuda_requested, bool candidate_requested,
                                                               ResidentCudaDenseBand band,
                                                               ResidentCudaRouterBand router,
                                                               ResidentCudaControllerBand controller,
                                                               std::span<const profile::DecodeWidthBand> receipts = {},
                                                               std::string_view device = {}) {
        const bool lossy = tier == profile::all_on::Tier::fast || tier == profile::all_on::Tier::turbo;
        const bool cuda = lossy && !hip && cuda_requested && band != ResidentCudaDenseBand::off;
        if (router == ResidentCudaRouterBand::inherit)
            router = candidate_requested ? ResidentCudaRouterBand::all : ResidentCudaRouterBand::off;
        ResidentDensePolicy policy{lossy && candidate_requested, cuda ? band : ResidentCudaDenseBand::off, hip};
        if (policy.cuda_band == ResidentCudaDenseBand::automatic && !device.empty()) {
            for (const auto& receipt : receipts) {
                if (!qualified_cuda_band(receipt, device)) continue;
                policy.cuda_receipts = receipts;
                policy.receipt_device = receipt.device;
                break;
            }
        }
        policy.cuda_router = lossy && !hip ? router : ResidentCudaRouterBand::off;
        policy.cuda_controller = lossy && !hip ? controller : ResidentCudaControllerBand::off;
        return policy;
    }

    [[nodiscard]] static ResidentDensePolicy from_env(profile::all_on::Tier tier, bool hip,
                                                      std::span<const profile::DecodeWidthBand> receipts = {},
                                                      std::string_view device = {}) {
        const char* raw = envcfg::text(cuda_candidate_control);
        const std::string_view value = raw ? raw : "";
        auto band = ResidentCudaDenseBand::off;
        if (value.empty() || value == "auto") band = ResidentCudaDenseBand::automatic;
        else if (value == "1") band = ResidentCudaDenseBand::all;
        else if (value == "32") band = ResidentCudaDenseBand::rows32;
        else if (value == "64") band = ResidentCudaDenseBand::rows33_to64;
        else if (value == "1024") band = ResidentCudaDenseBand::wide;
        const auto candidate = envcfg::flag(candidate_control, false, EnvFlagMatch::exact);
        if (hip || tier == profile::all_on::Tier::exact)
            return resolve(tier, hip, band != ResidentCudaDenseBand::off, candidate, band, receipts, device);
        const auto router = static_cast<ResidentCudaRouterBand>(
            envcfg::choice(cuda_router_control, {"inherit", "0", "1", "32", "64"}, 0));
        return resolve(tier, hip, band != ResidentCudaDenseBand::off, candidate, band,
                       router, resident_cuda_controller_band(), receipts, device);
    }

    // The HIP tight-row dot and the CUDA FP32 router have their own reduction order.
    [[nodiscard]] constexpr bool prefers_candidate(unsigned rows) const {
        return candidate && rows > short_rows;
    }

    [[nodiscard]] constexpr bool prefers_cuda_router(unsigned rows) const {
        if (rows < short_rows || rows > 64U) return false;
        return cuda_router == ResidentCudaRouterBand::all ||
            cuda_router == (rows == short_rows ? ResidentCudaRouterBand::rows32 : ResidentCudaRouterBand::rows33_to64);
    }

    [[nodiscard]] constexpr bool prefers_cuda_controller(ResidentAppendKind kind, unsigned rows) const {
        return kind != ResidentAppendKind::prefill && cuda_controller_band_admits(cuda_controller, rows);
    }

    [[nodiscard]] constexpr bool cuda_candidate() const {
        return cuda_band == ResidentCudaDenseBand::automatic ? !cuda_receipts.empty()
                                                           : cuda_band != ResidentCudaDenseBand::off;
    }

    [[nodiscard]] constexpr bool prefers_cuda_tensor(unsigned rows) const {
        if (rows < short_rows || rows > wide_rows) return false;
        switch (cuda_band) {
        case ResidentCudaDenseBand::off: return false;
        case ResidentCudaDenseBand::all: return true;
        case ResidentCudaDenseBand::rows32: return rows == short_rows;
        case ResidentCudaDenseBand::rows33_to64: return rows > short_rows && rows <= narrow_candidate_rows;
        case ResidentCudaDenseBand::wide: return rows > short_rows;
        case ResidentCudaDenseBand::automatic:
            return std::ranges::any_of(cuda_receipts, [&](const auto& receipt) {
                return qualified_cuda_band(receipt, receipt_device) &&
                    rows >= receipt.first_lane_count && rows <= receipt.last_lane_count;
            });
        }
        return false;
    }

    // A padded program must stay in the same numerical regime as its live rows.
    [[nodiscard]] constexpr unsigned graph_width(unsigned live_rows, unsigned width) const noexcept {
        if (width == 0U) return 0U;
        if (prefers_cuda_tensor(live_rows) != prefers_cuda_tensor(width) ||
            prefers_cuda_router(live_rows) != prefers_cuda_router(width) ||
            cuda_controller_band_admits(cuda_controller, live_rows) != cuda_controller_band_admits(cuda_controller, width) ||
            (hip && prefers_candidate(live_rows) != prefers_candidate(width)))
            return live_rows;
        return width;
    }

    [[nodiscard]] constexpr bool hip_packed_decode(ResidentAppendKind kind, bool packed,
                                                      bool wide_enabled) const {
        return wide_enabled && packed && kind != ResidentAppendKind::prefill;
    }

    [[nodiscard]] constexpr ResidentDenseRows packed_route(ResidentAppendKind kind, bool packed,
                                                           unsigned rows, bool packed_window = false) const {
        if (!packed || rows <= 1U) return ResidentDenseRows::automatic;
        if (rows <= short_rows && packed_window && kind == ResidentAppendKind::verify)
            return ResidentDenseRows::packed_window;
        if (kind != ResidentAppendKind::prefill && prefers_cuda_tensor(rows)) return ResidentDenseRows::tensor;
        return rows > short_rows ? ResidentDenseRows::packed : ResidentDenseRows::automatic;
    }

private:
    [[nodiscard]] static constexpr bool qualified_cuda_band(const profile::DecodeWidthBand& receipt,
                                                           std::string_view device) {
        return receipt.qualified && receipt.device == device && receipt.image == cuda_candidate_identity &&
            receipt.first_lane_count > short_rows && receipt.first_lane_count <= receipt.last_lane_count &&
            receipt.last_lane_count <= wide_rows;
    }
};

}  // namespace strix::serve
