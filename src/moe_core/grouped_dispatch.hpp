#pragma once

#include "core/microscaled_pretile.hpp"
#include "moe_core/device_grouped_plan.hpp"
#include "moe_core/expert_activation.hpp"
#include "moe_core/expert_major_plan.hpp"
#include "moe_core/expert_small_m.hpp"
#include "moe_core/grouped_rows.hpp"
#if defined(__CUDACC__) || defined(__HIPCC__)
#include "moe_core/grouped_calibration.hpp"
#endif
#include "moe_core/grouped_iu4a4_plan.hpp"
#include "moe_core/grouped_plan_tile.hpp"
#include "moe_core/grouped_mxfp8.hpp"
#include "moe_core/grouped_w4a4.hpp"
#include "strix/lowprec/expert_batch_decode.hpp"
#include "strix/profile/decline.hpp"
#include "strix/profile/moe_prefill.hpp"
#include "strix/serve/step_family_timer_device.hpp"

#if !defined(__CUDACC__) || defined(__HIPCC__)
#include "moe_core/grouped_microscaled.hpp"
#include "moe_core/hip_prefill_wide_tile.hpp"
#endif
#if defined(__HIPCC__)
#include "moe_core/grouped_iu4a4.hpp"
#endif

#if !defined(__HIPCC__)
#include "cuda/core/mma_tile.cuh"
#if defined(__CUDACC__)
#include "cuda/core/dense/row_plan.hpp"
#include "cuda/core/grouped_w4a4.hpp"
#include "strix/cuda_core/dense.hpp"
#endif
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <iostream>
#include <type_traits>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__HIPCC__)
#include "strix/device/runtime.hpp"

#include <chrono>
#endif

namespace strix::moe_core::grouped_dispatch {

using device_grouped::ExpertWeights;
using grouped_microscaled::TileRows;

// Whole multi-row prompts stay on the BF16 tile. Repacking the bank changes
// B's bytes, while regrouping only changes the expert-major row indices.
// The gfx1151 staged and N128 pretiles decode the same B and keep K16 order.
constexpr bool hip_repacked_prefill_rows_invariant(weight::microscaled::MatrixFormat format,
                                                   std::string_view target) noexcept {
    return format == weight::microscaled::MatrixFormat::nvfp4 && target.substr(0, target.find(':')) == "gfx1151";
}

// CUDA: a repacked NVFP4 bank runs the prompt tile that checkpoint NVFP4 layers already run inside a group (the narrow
// configuration changes only the per-layer format); the tall and staged schedules are bitwise equal, so a member's
// rows keep their solo bits. Other repacked formats have no grouped proof on CUDA.
constexpr bool cuda_repacked_prefill_rows_invariant(weight::microscaled::MatrixFormat format) noexcept {
    return format == weight::microscaled::MatrixFormat::nvfp4;
}

constexpr grouped_w4a4::Activations hip_prompt_expert_operands(grouped_w4a4::Activations requested,
                                                              bool checkpoint_bank) noexcept {
    using enum grouped_w4a4::Activations;
    return requested == iu4_rot && !checkpoint_bank ? bf16 : requested;
}

#if !defined(__CUDACC__) || defined(__HIPCC__)
struct HipBackend {
    static constexpr unsigned rows_per_tile = grouped_microscaled::kRowsPerTile;
    static constexpr auto fits = grouped_microscaled::fits;
    static constexpr bool supports_sp3 = true;
    static constexpr bool supports_affine4 = true;
    static constexpr bool supports_a8 = true;
    static constexpr bool supports_int4_g128 = true;
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto fits_matrix_tile = grouped_microscaled::fits_tile<Format>;

#if defined(__HIPCC__)
    using Status = hipError_t;
    using Stream = hipStream_t;
    static constexpr auto success = hipSuccess;
    static constexpr auto invalid_value = hipErrorInvalidValue;
    static constexpr auto gather = grouped_rows::gather;
    // Gate-up reads token rows in place (grouped_microscaled::IndirectArgs): one BF16 image instead of top_k copies.
    static constexpr auto token_rows = grouped_rows::token_rows;
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto launch_projection = grouped_microscaled::launch<Format>;
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto launch_activated = grouped_microscaled::launch_activated<Format>;
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto launch_indirect = grouped_microscaled::launch_indirect<Format>;
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto launch_activated_indirect = grouped_microscaled::launch_activated_indirect<Format>;
    // Down storing the BF16 image of its sums + the combine reading it (Workspace::nan_seen; same output bits).
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto launch_image = grouped_microscaled::launch_image<Format>;
    static constexpr auto combine_image = grouped_rows::combine_image;
    template<unsigned Experts, unsigned TopK>
    using Planner = device_grouped::Planner<Experts, TopK>;
    template<unsigned Experts, unsigned TopK>
    static constexpr auto materialize = device_grouped::enqueue<Experts, TopK>;
    template<unsigned Experts, unsigned TopK>
    static constexpr auto materialize_sparse = device_grouped::enqueue_sparse<Experts, TopK>;
    // Rotated integer A4W4 operand class (moe_core/grouped_iu4a4.hpp; iu4 WMMA).
    static constexpr auto launch_iu4a4 = grouped_iu4a4::launch;
    static constexpr bool small_form = true;  // grouped_microscaled::Form::small_f16
    static constexpr bool register_decode = true;
#endif
};
#endif

#if !defined(__HIPCC__)
struct CudaBackend {
    static constexpr unsigned rows_per_tile = cuda::core::mma::microscaled::kRowsPerTile;
    // The tall body takes the plan tile (grouped_plan_tile.hpp): a 64-row panel runs its r64 form.
    static constexpr bool tall_plan_tile = true;
    // BF16 tile forms 16 (decode body) / 64 / 128 (tall) store the same bits: bf16_panel_descriptor_rows may re-cut.
    static constexpr bool bf16_panel = true;
    static constexpr bool supports_a8 = true;
    static constexpr bool supports_int4_g128 = true;
    static constexpr auto fits = cuda::core::mma::microscaled::fits;
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto fits_matrix_tile = cuda::core::mma::microscaled::fits_tile<Format>;
    // Decode-form tile of the down projection with the activation prologue (Workspace::activation_prologue).
    static constexpr unsigned activated_down_rows = cuda::core::mma::microscaled::kDecodeRows;
    static constexpr unsigned activated_down_outputs = cuda::core::mma::microscaled::kDecodeOutputs;

#if defined(__CUDACC__)
    using Status = cudaError_t;
    using Stream = cudaStream_t;
    static constexpr auto success = cudaSuccess;
    static constexpr auto invalid_value = cudaErrorInvalidValue;
    static constexpr auto status_message = cudaGetErrorString;
    static constexpr auto gather = grouped_rows::gather;
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto launch_projection = cuda::core::mma::microscaled::launch<Format>;
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto launch_activated_down = cuda::core::mma::microscaled::launch_activated_down<Format>;
    template<weight::microscaled::MatrixFormat Format>
    static constexpr auto launch_gathered_gate_up = cuda::core::mma::microscaled::launch_gathered_gate_up<Format>;
    template<unsigned Experts, unsigned TopK>
    using Planner = device_grouped::Planner<Experts, TopK>;
    template<unsigned Experts, unsigned TopK>
    static constexpr auto materialize = device_grouped::enqueue<Experts, TopK>;
    // One-launch plan of a short decode chunk (Workspace::sparse_plan; the tables PackedPlan + materialize write).
    template<unsigned Experts, unsigned TopK>
    static constexpr auto materialize_sparse = device_grouped::enqueue_sparse<Experts, TopK>;
    // FAST W4A4 operand class (moe_core/grouped_w4a4.hpp; sm_120 block-scaled FP4).
    static cudaError_t quantize_w4a4(const grouped_w4a4::QuantizeArgs<float>& a, cudaStream_t s, grouped_w4a4::ScaleRule r) {
        return cuda::core::grouped_w4a4::quantize(a, s, r);
    }
    static cudaError_t quantize_w4a4(const grouped_w4a4::QuantizeArgs<std::uint16_t>& a, cudaStream_t s,
                                     grouped_w4a4::ScaleRule r) {
        return cuda::core::grouped_w4a4::quantize(a, s, r);
    }
    static constexpr auto launch_mxfp8 = cuda::core::grouped_w4a4::launch_mxfp8;
    static constexpr auto native_mxfp8_supported = cuda::core::grouped_w4a4::native_mxfp8_supported;
    static constexpr auto quantize_mxfp8 = cuda::core::grouped_w4a4::quantize_mxfp8;
    static constexpr auto launch_mxfp8_image = cuda::core::grouped_w4a4::launch_mxfp8_image;
    static cudaError_t launch_w4a4(const grouped_w4a4::Args& a, cudaStream_t s) { return cuda::core::grouped_w4a4::launch(a, s); }
    // Small-M plan-driven expert GEMM of the block-scaled decode / verify launch (moe_core/expert_small_m.hpp).
    using SmallMArgs = cuda::core::grouped_w4a4::SmallMArgs;
    static constexpr auto small_m_gate = cuda::core::grouped_w4a4::small_m_gate;
    static constexpr auto small_m_down = cuda::core::grouped_w4a4::small_m_down;
    static constexpr auto small_m_fused = cuda::core::grouped_w4a4::small_m_fused;
#endif
};
#endif

// Early-release instances of the gather and the expert activation (grouped_rows / expert_activation release_dependents):
// only on a backend whose tall body launches with a programmatic dependency in this process (grouped_plan_tile).
template<class Backend>
inline bool release_tall_pdl() {
    if constexpr (requires { Backend::tall_plan_tile; }) return grouped_plan_tile::tall_pdl_process();
    else return false;
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
// Preserve FP32 router projection accumulation and row order.
template<class Config>
inline cudaError_t cuda_router_logits(const cuda_core::DenseWeight& router, unsigned rows,
                                      std::span<const float> input, std::span<float> logits, cudaStream_t stream) {
    const auto input_elements = std::size_t{rows} * Config::hidden;
    const auto output_elements = std::size_t{rows} * Config::experts;
    if (rows == 0U || rows > Config::max_rows || !router.data ||
        router.in != Config::hidden || router.out != Config::experts ||
        (router.format != cuda_core::WeightFormat::bf16 && router.format != cuda_core::WeightFormat::f32) ||
        input.size() < input_elements || logits.size() < output_elements) return cudaErrorInvalidValue;
    for (unsigned first = 0; first < rows;) {
        const unsigned count = std::min(cuda_core::kFp32GridMaxRows, rows - first);
        const auto status = cuda_core::dense_fp32_rows_grid(
            router, input.data() + std::size_t{first} * Config::hidden,
            logits.data() + std::size_t{first} * Config::experts, count, stream);
        if (status != cudaSuccess) return status;
        first += count;
    }
    return cudaSuccess;
}
#endif

struct ExpertCalibration;

struct RegisterScales {
    const core::Nvfp4Bf16ScaleCache* gate_up{};
    const core::Nvfp4Bf16ScaleCache* down{};
};

struct SparsePretile {
    const std::uint8_t* gate_up{};
    const std::uint8_t* down{};
    bool wide{};
    // The operand format of the image (nvfp4, or sp3 for the SP3 N128 trait: core::microscaled_pretile::Sp3WideOperand).
    weight::microscaled::MatrixFormat format{weight::microscaled::MatrixFormat::nvfp4};
};

#if defined(__HIPCC__)
// One immutable image for each resident NVFP4 bank. Source matrices are
// host-owned descriptors, so no weight reads or device kernels are needed.
class RegisterScaleBank {
    using Cache = core::Nvfp4Bf16ScaleCache;
    using Buffer = device::native::Buffer<Cache>;

public:
    template <class Bank>
    RegisterScaleBank(unsigned banks, Bank source, hipStream_t stream) : banks_(banks) {
        std::vector<Cache> host;
        for (unsigned i = 0; i < banks; ++i) {
            const auto matrices = source(i);
            if (matrices.empty()) continue;
            const auto count = matrices.size();
            host.resize(2U * count);
            for (std::size_t e = 0; e < count; ++e) {
                host[e] = Cache::build(matrices[e].gate_up);
                host[count + e] = Cache::build(matrices[e].down);
            }
            auto image = std::make_unique<Buffer>(host.size());
            // A load-only copy, published before any forward or capture.
            device::native::copy(image->data(), host.data(), host.size() * sizeof(Cache),
                                 device::native::host_to_device, stream);
            device::native::synchronize(stream);
            banks_[i] = std::move(image);
        }
    }

    [[nodiscard]] RegisterScales view(unsigned bank) const {
        const auto& image = banks_[bank];
        if (!image) return {};
        return {image->data(), image->data() + image->span().size() / 2U};
    }

private:
    std::vector<std::unique_ptr<Buffer>> banks_;
};

inline bool needs_register_scales(lowprec::ExpertBatchDecodeCapability caps) {
    using namespace grouped_microscaled::register_wmma;
    return (caps.register_wmma && crossover() != 0U) ||
           (caps.includes_verify && !caps.register_wmma && caps.min_rows != 0U && sparse_scale_cache() && sparse_device());
}

inline bool uses_wide_pretile(lowprec::ExpertBatchDecodeCapability caps = {}) {
    using namespace grouped_microscaled::register_wmma;
    return caps.uses_hip_fp16() || wide_pretile_enabled() || short_wmma_enabled();
}

inline bool needs_sparse_pretile(lowprec::ExpertBatchDecodeCapability caps, bool stable_weights) {
    using namespace grouped_microscaled::register_wmma;
    return stable_weights && (caps.uses_hip_fp16() ||
        (caps.includes_verify && !caps.register_wmma && caps.min_rows != 0U &&
         (uses_wide_pretile() || sparse_pretile()))) && sparse_device();
}

inline unsigned pretile_tile_capacity(unsigned rows, unsigned top_k, unsigned experts, bool image_ready,
                                     lowprec::ExpertBatchDecodeCapability caps = {}) {
    using namespace grouped_microscaled;
    if (!image_ready || (!caps.uses_hip_fp16() && !register_wmma::wide_pretile_enabled())) return 0U;
    const unsigned short_rows = std::min(rows, kPretileM64MinRows - 1U);
    const unsigned paired = device_grouped::tile_bound(short_rows, top_k, experts,
                                                        pretile_descriptor_rows(Schedule::pretile_m32));
    const unsigned tall = device_grouped::tile_bound(rows, top_k, experts, pretile_descriptor_rows(Schedule::pretile_m64));
    return std::max(paired, tall);
}

// Secondary packed image for the HIP grouped projections. The original
// owner supplies immutable device matrices for packed and diagnostic routes.
class SparsePretileBank {
    using Buffer = device::native::Buffer<std::uint8_t>;
    struct Image {
        std::unique_ptr<Buffer> bytes;
        std::size_t gate_bytes{};
    };
public:
    // Bytes the image would hold, before allocating it (load-time memory admission).
    template<class Bank>
    [[nodiscard]] static std::size_t resident_bytes(unsigned banks, Bank source, unsigned experts, bool wide = false,
                                                    weight::microscaled::MatrixFormat format =
                                                        weight::microscaled::MatrixFormat::nvfp4) {
        std::size_t total = 0U;
        for (unsigned bank = 0; bank < banks; ++bank) {
            const auto matrices = source(bank);
            if (matrices.empty() || matrices.size() != experts) continue;
            const auto& first = matrices.front();
            total += (matrix_bytes(first.gate_up, wide, format) + matrix_bytes(first.down, wide, format)) * experts;
        }
        return total;
    }

    // format sp3: the SP3 N128 image (wide only) of SP3 banks; nvfp4: the incumbent image of NVFP4 banks.
    template<class Bank>
    SparsePretileBank(unsigned banks, Bank source, std::span<const ExpertWeights> device_matrices,
                      unsigned experts, hipStream_t stream, bool wide = false,
                      weight::microscaled::MatrixFormat format = weight::microscaled::MatrixFormat::nvfp4)
        : banks_(banks), wide_(wide), format_(format) {
        namespace tile = core::microscaled_pretile;
        const bool sp3 = format == weight::microscaled::MatrixFormat::sp3;
        if ((sp3 && !wide) || (!sp3 && format != weight::microscaled::MatrixFormat::nvfp4))
            throw std::invalid_argument("grouped MoE: sparse pretile format");
        if (experts == 0U || banks > device_matrices.size() / experts)
            throw std::invalid_argument("grouped MoE: incomplete sparse pretile descriptors");
        const auto start = std::chrono::steady_clock::now();
        std::size_t resident_bytes = 0U;
        for (unsigned bank = 0; bank < banks; ++bank) {
            const auto matrices = source(bank);
            if (matrices.empty()) continue;
            const auto& first = matrices.front();
            const auto gate_bytes = matrix_bytes(first.gate_up, wide, format);
            const auto down_bytes = matrix_bytes(first.down, wide, format);
            if (gate_bytes == 0U || down_bytes == 0U) continue;
            constexpr auto max = std::numeric_limits<std::size_t>::max();
            if (matrices.size() != experts || gate_bytes > max - down_bytes ||
                gate_bytes + down_bytes > (max - resident_bytes) / experts)
                throw std::invalid_argument("grouped MoE: invalid sparse pretile bank size");
            for (const auto& matrix : matrices) {
                if (!fits(matrix.gate_up, first.gate_up) || !fits(matrix.down, first.down))
                    throw std::invalid_argument("grouped MoE: invalid sparse pretile matrix");
            }
            auto& image = banks_[bank];
            image.gate_bytes = gate_bytes * experts;
            const auto bytes = image.gate_bytes + down_bytes * experts;
            image.bytes = std::make_unique<Buffer>(bytes);
            const auto* device_bank = device_matrices.subspan(std::size_t{bank} * experts, experts).data();
            const auto pack = [&]<bool Wide, weight::microscaled::MatrixFormat Format>() {
                device::native::check(tile::enqueue<&ExpertWeights::gate_up, true, Wide, ExpertWeights, Format>(
                    device_bank, experts, image.bytes->data(), static_cast<unsigned>(first.gate_up.columns),
                    static_cast<unsigned>(first.gate_up.rows), stream), "prepack sparse gate/up");
                device::native::check(tile::enqueue<&ExpertWeights::down, false, Wide, ExpertWeights, Format>(
                    device_bank, experts, image.bytes->data() + image.gate_bytes,
                    static_cast<unsigned>(first.down.columns), static_cast<unsigned>(first.down.rows), stream),
                    "prepack sparse down");
            };
            // Qualified enumerators: a using-enum here would hide the local flag sp3 behind MatrixFormat::sp3.
            using Mf = weight::microscaled::MatrixFormat;
            if (sp3) pack.template operator()<true, Mf::sp3>();
            else if (wide) pack.template operator()<true, Mf::nvfp4>();
            else pack.template operator()<false, Mf::nvfp4>();
            resident_bytes += bytes;
        }
        device_bytes_ = resident_bytes;
        if (resident_bytes == 0U) return;
        device::native::synchronize(stream);
        const auto millis = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::fprintf(stderr, "strix-hip-moe-pretile bytes=%zu load_ms=%.3f panel=%u%s\n",
                     resident_bytes, millis, wide ? tile::kWideColumns : tile::kColumns, sp3 ? " format=sp3" : "");
    }

    // Bytes the built image holds (0: no NVFP4 bank was eligible, the image is inactive).
    [[nodiscard]] std::size_t device_bytes() const { return device_bytes_; }

    [[nodiscard]] SparsePretile view(unsigned bank) const {
        const auto& image = banks_[bank];
        if (!image.bytes) return {};
        return {image.bytes->data(), image.bytes->data() + image.gate_bytes, wide_, format_};
    }

private:
    static std::size_t matrix_bytes(const weight::microscaled::PackedMatrix& matrix, bool wide,
                                    weight::microscaled::MatrixFormat format) {
        namespace tile = core::microscaled_pretile;
        if (format == weight::microscaled::MatrixFormat::sp3)
            return wide ? tile::sp3_wide_matrix_bytes(matrix.columns, matrix.rows) : 0U;
        return tile::matrix_bytes(matrix.columns, matrix.rows, wide ? tile::kWideColumns : tile::kColumns);
    }

    static bool fits(const weight::microscaled::PackedMatrix& matrix,
                     const weight::microscaled::PackedMatrix& shape) {
        using weight::microscaled::RowOrder;
        return matrix.rows == shape.rows && matrix.columns == shape.columns &&
               matrix.rows <= std::numeric_limits<unsigned>::max() && matrix.columns <= std::numeric_limits<unsigned>::max() &&
               matrix.codes && reinterpret_cast<std::uintptr_t>(matrix.codes) % 16U == 0U && matrix.block_scales &&
               (matrix.row_order == RowOrder::contiguous || matrix.row_order == RowOrder::interleaved_halves);
    }

    std::vector<Image> banks_;
    bool wide_;
    weight::microscaled::MatrixFormat format_;
    std::size_t device_bytes_ = 0U;
};

inline lowprec::ExpertBatchDecodeCapability bind_resident_fp16_pretile(lowprec::ExpertBatchDecodeCapability caps,
        const SparsePretileBank* bank, unsigned banks, std::ostream& receipt) {
    if (!caps.uses_hip_fp16()) return caps;
    for (unsigned i = 0U; bank && i < banks; ++i) {
        const auto image = bank->view(i);
        if (image.wide && image.gate_up && image.down && image.format == weight::microscaled::MatrixFormat::nvfp4) {
            std::fprintf(stderr, "strix-hip-moe-pretile arithmetic=%s\n", lowprec::hip_grouped_fp16_identity(caps.hip_fp16).data());
            return caps;
        }
    }
    profile::record_decline({std::string(lowprec::kHipGroupedFp16DecodeIdentity),
        std::string(lowprec::hip_grouped_fp16_value(caps.hip_fp16)), "0",
        profile::DeclineOrigin::load, {}, "requires a resident N128 NVFP4 pretile"}, receipt);
    caps.hip_fp16 = lowprec::HipGroupedFp16::off;
    return caps;
}

#endif

struct Workspace {
    // Gather/activation reuse BF16, gate-up/down reuse FP32, in stream order.
    std::span<std::uint16_t> bf16;
    std::span<float> fp32;
    // Optional separate BF16 activation rows (assignments x intermediate, 16-byte aligned). Where the backend has an
    // activated gate-up and this holds the rows, gate-up stores the activations here as its epilogue (no FP32
    // [gate | up] image, no activation launch) and down reads them here; otherwise the two-step form runs.
    std::span<std::uint16_t> activation{};
    // Optional NVFP4 image of the assignment rows (256-byte aligned, WorkspaceElements::nvfp4 bytes) for the FAST W4A4 operand
    // class (DevicePlan::activations = nvfp4); both projections reuse it in stream order.
    std::span<std::uint8_t> nvfp4{};
    // Optional device word (zero before the first use, then left to the dispatch) for the BF16 down image of the
    // epilogue form (HIP): down stores bf16 sums into the bf16 rows, dead once gate-up has read them, and the combine
    // reads that image (half the bytes of the FP32 rows); a NaN sum is also kept whole in fp32 and raises the word, so
    // the combine reads it there (grouped_rows::combine_image: the output bits of combine for every sum).
    unsigned* nan_seen{};
    const ExpertCalibration* calibration{};
    RegisterScales register_scales{};
    SparsePretile sparse_pretile{};
    grouped_microscaled::Arithmetic arithmetic{};
    // Small-M plan-driven arena of the block-scaled decode / verify launch (empty: off; moe_core/expert_small_m.hpp).
    expert_small_m::Workspace small_m{};
#if defined(__HIPCC__)
    // Optional one-row MoE tail (post convolution + residual add) for the short-WMMA image route: where admitted, the
    // down launch also runs the combine and this tail as its per-panel epilogue (grouped_microscaled::launch_image_combine)
    // and *down_tail_done is set; otherwise it stays false and the caller runs its own convolution and add.
    const grouped_microscaled::DownTail* down_tail{};
    bool* down_tail_done{};
#endif
    // Optional window tail of the combine (grouped_rows::CombineWindowTail: tape store, post convolution, history commit
    // and residual add of a decode window). Where the visit's combine is grouped_rows::combine and admits it, the
    // combine launch runs the tail and *combine_tail_done is set; otherwise the caller runs its own launches.
    const grouped_rows::CombineWindowTail* combine_tail{};
    bool* combine_tail_done{};
    // Visit cut, site moe_plan (CUDA): the CSR tables, the two permutations and the tile descriptors of a short decode
    // chunk come from one launch (device_grouped::enqueue_sparse) instead of the scratch clear, count, scan, scatter
    // and materialize launches. Integer tables: the same words wherever both write (device_grouped::sparse_plan_admits).
    bool sparse_plan{};
    // Visit cut, site expert_prologue (CUDA, BF16 operands): the down projection computes its BF16 activation pairs
    // from the gate-up FP32 rows with the activation launch's function (no activation launch) and stores its sums in
    // the BF16 rows' bytes, dead once gate-up has read the gathered tokens; the combine reads them there.
    bool activation_prologue{};
    // Visit cut, site gather_gate_up (CUDA, BF16 operands): the gate-up tile reads the FP32 token rows through the
    // plan's assignment map and encodes them itself (the gather's function), so no gather launch runs and the BF16
    // rows keep no gathered copy.
    bool gather_prologue{};
    // FAST class (lever moe-route-fold, never EXACT), with activation_prologue: the route weight multiplies the
    // activation before its BF16 store and the combine adds the down rows unweighted.
    bool route_fold{};
};

// Bytes of the BF16 rows hold the FP32 down rows of the prologue form (the buffers are sized for the largest chunk).
template<class Config>
constexpr bool activation_prologue_fits(const Workspace& workspace, std::size_t assignments) {
    return workspace.bf16.size() * sizeof(std::uint16_t) >= assignments * Config::hidden * sizeof(float);
}
// Launches of the expert stage of a grouped BF16 visit: gather, gate-up, activation, down.
constexpr unsigned expert_stage_launches(bool prologue, bool gathered = false) {
    return 4U - (prologue ? 1U : 0U) - (gathered ? 1U : 0U);
}

struct Bf16Combine;

// The visit's combine launch, with the workspace's window tail where it is bound and admitted.
// weighted = false: down rows that already carry their route weight (FAST class, Workspace::route_fold).
template <class Config, class Stream>
inline auto launch_combine(const grouped_rows::CombineArgs& combine, const Workspace& workspace, Stream stream,
                           [[maybe_unused]] bool weighted = true) {
    (void)workspace;  // read by the device combine-tail form only
#if defined(__HIPCC__) || defined(__CUDACC__)
    if constexpr (std::is_same_v<typename Config::Combine, Bf16Combine>) {
        if (workspace.combine_tail && grouped_rows::combine_window_admits(combine, *workspace.combine_tail)) {
            if (workspace.combine_tail_done) *workspace.combine_tail_done = true;
#if defined(__CUDACC__) && !defined(__HIPCC__)
            if (!weighted) return grouped_rows::combine_window<false>(combine, *workspace.combine_tail, stream);
#endif
            return grouped_rows::combine_window(combine, *workspace.combine_tail, stream);
        }
#if defined(__CUDACC__) && !defined(__HIPCC__)
        if (!weighted) return grouped_rows::combine_down<false>(combine, stream);
#endif
    }
#endif
    return Config::Combine::launch(combine, stream);
}

struct WorkspaceElements {
    std::size_t bf16;
    std::size_t fp32;
    std::size_t activation{};  // Workspace::activation rows for the epilogue form.
    std::size_t nvfp4{};       // Workspace::nvfp4 bytes for the W4A4 operand class.
};

// `activations` sizes WorkspaceElements::nvfp4 for that operand class (grouped_w4a4::image_bytes): every one-term class (and
// the bf16 default) needs exactly the one-term image; only a two-term class reserves its larger image.
template<class Config>
constexpr WorkspaceElements workspace_requirement(
    unsigned rows, grouped_w4a4::Activations activations = grouped_w4a4::Activations::bf16) {
    static_assert(Config::hidden > 0U && Config::intermediate > 0U &&
                  Config::intermediate <= std::numeric_limits<unsigned>::max() / 2U);
    static_assert(Config::top_k > 0U && Config::top_k <= Config::experts);
    constexpr auto fp32_width = std::max(Config::hidden, 2U * Config::intermediate);
    const auto assignments = std::uint64_t{rows} * Config::top_k;
    if (rows == 0U || rows > Config::max_rows || assignments > std::numeric_limits<unsigned>::max() ||
        assignments > std::numeric_limits<std::size_t>::max() / sizeof(float) / fp32_width) {
        return {};
    }
    const auto count = static_cast<std::size_t>(assignments);
    const auto nvfp4_class = grouped_w4a4::for_weight_format(activations, weight::microscaled::MatrixFormat::nvfp4);
    auto image = grouped_w4a4::image_bytes(nvfp4_class, count, Config::hidden, Config::intermediate);
    if (grouped_w4a4::uses_mxfp8(activations))
        image = std::max(image, grouped_w4a4::mxfp8_image_bytes(rows, count, Config::hidden, Config::intermediate));
    return {count * std::max(Config::hidden, Config::intermediate), count * fp32_width, count * Config::intermediate, image};
}

template<class Config>
inline WorkspaceElements workspace_elements(
    unsigned rows, grouped_w4a4::Activations activations = grouped_w4a4::Activations::bf16) {
    const auto need = workspace_requirement<Config>(rows, activations);
    if (need.bf16 == 0U) throw std::invalid_argument("grouped MoE: invalid row count");
    return need;
}

// enqueue's image admission for the W4A4 operand class: a 256-byte aligned Workspace::nvfp4 of at least the class's image
// bytes for `rows` (a one-term class admits exactly the one-term image).
template<class Config>
inline bool nvfp4_image_fits(std::span<const std::uint8_t> image, unsigned rows, grouped_w4a4::Activations activations) {
    const auto need = workspace_requirement<Config>(rows, activations).nvfp4;
    return need != 0U && image.size() >= need && reinterpret_cast<std::uintptr_t>(image.data()) % 256U == 0U;
}

template<class Config, class Backend>
inline constexpr bool has_sp3 = requires {
    requires Config::supports_sp3;
    requires Backend::supports_sp3;
};

template<class Config, class Backend>
inline constexpr bool has_affine4 = requires {
    requires Config::supports_affine4;
    requires Backend::supports_affine4;
};

template<class Backend>
inline constexpr bool has_int4_g128 = requires {
    requires Backend::supports_int4_g128;
};

template<class Backend>
inline constexpr bool has_a8 = requires {
    requires Backend::supports_a8;
};

template<class Config, class Backend>
inline bool fits_tile(unsigned layer, typename Config::Projection projection, const TileRows& tile) {
    using Projection = typename Config::Projection;
    using weight::microscaled::MatrixFormat;
    if (layer >= Config::layers || (projection != Projection::gate_up && projection != Projection::down) ||
        tile.weights.row_order != Config::row_order(projection)) return false;
    const bool gate_up = projection == Projection::gate_up;
    const unsigned inputs = gate_up ? Config::hidden : Config::intermediate;
    const unsigned outputs = gate_up ? 2U * Config::intermediate : Config::hidden;
    switch (Config::format(layer)) {
    case MatrixFormat::nvfp4: return Backend::template fits_matrix_tile<MatrixFormat::nvfp4>(tile, inputs, outputs);
    case MatrixFormat::mxfp8: return Backend::template fits_matrix_tile<MatrixFormat::mxfp8>(tile, inputs, outputs);
    case MatrixFormat::sp3:
        if constexpr (has_sp3<Config, Backend>)
            return Backend::template fits_matrix_tile<MatrixFormat::sp3>(tile, inputs, outputs);
        break;
    case MatrixFormat::affine4:
        if constexpr (has_affine4<Config, Backend>)
            return Backend::template fits_matrix_tile<MatrixFormat::affine4>(tile, inputs, outputs);
        break;
        default: break;
    }
    return false;
}

// IndirectArgs (input rows read in place) select the backend's indirect launchers.
template<class A>
inline constexpr bool in_place_rows = std::is_same_v<A, grouped_microscaled::IndirectArgs>;

template<class Config, class Backend, class A = grouped_microscaled::Args>
inline typename Backend::Status project(unsigned layer, const A& args, typename Backend::Stream stream) {
    using weight::microscaled::MatrixFormat;
    switch (Config::format(layer)) {
    case MatrixFormat::nvfp4:
        if constexpr (in_place_rows<A>) return Backend::template launch_indirect<MatrixFormat::nvfp4>(args, stream);
        else return Backend::template launch_projection<MatrixFormat::nvfp4>(args, stream);
    case MatrixFormat::mxfp8:
        if constexpr (in_place_rows<A>) return Backend::template launch_indirect<MatrixFormat::mxfp8>(args, stream);
        else return Backend::template launch_projection<MatrixFormat::mxfp8>(args, stream);
    case MatrixFormat::sp3:
        if constexpr (has_sp3<Config, Backend>) {
            if constexpr (in_place_rows<A>) return Backend::template launch_indirect<MatrixFormat::sp3>(args, stream);
            else return Backend::template launch_projection<MatrixFormat::sp3>(args, stream);
        }
        break;
    case MatrixFormat::affine4:
        if constexpr (has_affine4<Config, Backend>) {
            if constexpr (in_place_rows<A>) return Backend::template launch_indirect<MatrixFormat::affine4>(args, stream);
            else return Backend::template launch_projection<MatrixFormat::affine4>(args, stream);
        }
        break;
        default: break;
    }
    return Backend::invalid_value;
}

// A backend with an activated gate-up projection and a configuration whose activation exposes its caps.
template<class Config, class Backend>
inline constexpr bool activation_epilogue = requires {
    Backend::template launch_activated<weight::microscaled::MatrixFormat::nvfp4>;
    Config::Activation::gate_cap;
    Config::Activation::up_cap;
};

// Admission uses host-visible shape and storage before the router or the
// projection launcher sees the selected schedule.
template<class Config, class Backend>
inline const char* wide_wmma_refusal(unsigned rows, weight::microscaled::MatrixFormat format,
                                     const Workspace& workspace, bool incompatible_operands = false) {
    using Format = weight::microscaled::MatrixFormat;  // MSVC: no using-enum through the alias in templates
    namespace pretile = core::microscaled_pretile;
    if (incompatible_operands || (format != Format::nvfp4 && format != Format::mxfp8 && format != Format::sp3)) return "incompatible expert operands";
    if (pretile::matrix_bytes(Config::hidden, 2U * Config::intermediate, pretile::kWideColumns) == 0U ||
        pretile::matrix_bytes(Config::intermediate, Config::hidden, pretile::kWideColumns) == 0U)
        return "expert geometry requires K64 and N128 panels";
    if constexpr (!activation_epilogue<Config, Backend>) return "backend has no activated gate/up projection";
    const auto required = workspace_requirement<Config>(rows).activation;
    if (required == 0U || workspace.activation.size() < required ||
        reinterpret_cast<std::uintptr_t>(workspace.activation.data()) % 16U != 0U)
        return "activation workspace is too small or misaligned";
    const auto& image = workspace.sparse_pretile;
    if (format == Format::nvfp4 && (!image.wide || !image.gate_up || !image.down)) return "N128 pretiled bank is absent";
    if (format == Format::sp3 && (!image.wide || !image.gate_up || !image.down || image.format != Format::sp3))
        return "SP3 N128 image is absent";
    return nullptr;
}

#if defined(__HIPCC__)
template<class Config, class Backend>
inline const char* short_wmma_refusal(unsigned rows) {
    if (!grouped_microscaled::register_wmma::sparse_device()) return "device has no short WMMA schedule";
    device_grouped::Args geometry{};
    geometry.rows = rows;
    geometry.top_k = Config::top_k;
    geometry.rows_per_tile = Backend::rows_per_tile;
    return device_grouped::fits_sparse_decode(geometry) ? nullptr : "sparse CSR assignment capacity";
}

template<class Config, class Backend = HipBackend>
inline grouped_microscaled::Schedule bind_short_schedule(grouped_microscaled::Schedule schedule,
        unsigned rows, weight::microscaled::MatrixFormat format, const Workspace& workspace,
        bool incompatible_operands = false) {
    using namespace grouped_microscaled;
    if (!register_wmma::short_wmma_enabled() || schedule != Schedule::sparse_decode ||
        rows == 0U || rows > kSparseDecodeRows) return schedule;
    const char* reason = short_wmma_refusal<Config, Backend>(rows);
    if (!reason) reason = wide_wmma_refusal<Config, Backend>(rows, format, workspace, incompatible_operands);
    if (!reason) return Schedule::short_wmma;
    profile::record_decline({"STRIX_HIP_MOE_SHORT_WMMA", "on", "incumbent",
                             profile::DeclineOrigin::backend, {}, reason}, std::cerr);
    return schedule;
}

template<class Config, class Backend = HipBackend>
inline grouped_microscaled::Schedule bind_pretile_schedule(grouped_microscaled::Schedule schedule,
        unsigned rows, weight::microscaled::MatrixFormat format, const Workspace& workspace,
        lowprec::ExpertBatchDecodeCapability caps, bool prefill, bool has_projection_override) {
    using namespace grouped_microscaled;
    using enum weight::microscaled::MatrixFormat;
    // Tall prompt passes keep the incumbent tile program (pretile_prompt_admitted: same bits, measured faster).
    const bool target = (schedule == Schedule::sparse_decode && rows <= kPretileDecodeRows) ||
        (prefill && caps.includes_verify && !caps.register_wmma && caps.min_rows != 0U &&
         pretile_prompt_admitted(rows, prefill, register_wmma::pretile_prompt_forced()));
    // STRIX_HIP_MOE_SHORT_WMMA=0 keeps the <= 8-row passes on the sparse program even when the wide program runs.
    const bool short_off = pretile_schedule(rows, prefill) == Schedule::short_wmma && !register_wmma::short_wmma_enabled();
    if (register_wmma::wide_pretile_enabled() && target && rows != 0U && format == nvfp4 && !short_off) {
        // BF16 program only: the FP16 trait (bind_pretile_program) keeps pretile_m64.
        const auto candidate = pretile_schedule(rows, prefill, register_wmma::pretile_m128_enabled());
        const char* reason = !register_wmma::sparse_device() ? "device has no pretile WMMA schedule" : nullptr;
        if (!reason && candidate == Schedule::short_wmma) reason = short_wmma_refusal<Config, Backend>(rows);
        if (!reason) reason = wide_wmma_refusal<Config, Backend>(rows, format, workspace, has_projection_override);
        if (!reason) return candidate;
        profile::record_decline({"STRIX_HIP_MOE_PRETILE_WIDE", "on", "incumbent",
                                 profile::DeclineOrigin::backend, {}, reason}, std::cerr);
        return schedule;
    }
    return bind_short_schedule<Config, Backend>(schedule, rows, format, workspace, has_projection_override);
}

// The pretile program binds one arithmetic for both projections of a visit. TURBO's FP16 trait
// (lowprec::ExpertBatchDecodeCapability::hip_fp16) reuses the incumbent pretile geometry and its refusals.
struct PretileProgram {
    grouped_microscaled::Schedule schedule;
    grouped_microscaled::Arithmetic arithmetic;

    [[nodiscard]] constexpr bool fp16() const {
        return grouped_microscaled::is_fp16(arithmetic);
    }
};

template<class Config, class Backend = HipBackend>
inline PretileProgram bind_pretile_program(grouped_microscaled::Schedule schedule,
        unsigned rows, weight::microscaled::MatrixFormat format, const Workspace& workspace,
        lowprec::ExpertBatchDecodeCapability caps, bool prefill, bool has_projection_override) {
    using namespace grouped_microscaled;
    // FP16 serves every height. A row's FP16 bits do not depend on the pass height (each schedule runs the same
    // K16 chain), but FP16 and BF16 differ, so a height cliff made a row's bits depend on which rows shared its
    // pass: a served verify pass is lanes x (1 + depth) plus admitted rows, which crosses 64 with request timing.
    // Decode passes above kPretileDecodeRows take the prefill geometry, which pretile_tile_capacity provisions.
    const bool post_down = caps.hip_fp16 == lowprec::HipGroupedFp16::postweighted;
    if (caps.uses_hip_fp16() && rows != 0U && format == weight::microscaled::MatrixFormat::nvfp4) {
        // STRIX_HIP_PREFILL_MOE_WIDE (hip_prefill_wide_tile.hpp): TURBO 128-row FP16 descriptors from 256 prefill rows;
        // verify and decode passes keep the M64 FP16 chain.
        const auto candidate = prefill_wide_schedule(pretile_schedule(rows, prefill || rows > kPretileDecodeRows), rows,
                                                     prefill, register_wmma::prefill_wide_enabled());
        const char* reason = !register_wmma::sparse_device() ? "device has no pretile WMMA schedule" : nullptr;
        if (!reason && candidate == Schedule::short_wmma) reason = short_wmma_refusal<Config, Backend>(rows);
        if (!reason) reason = wide_wmma_refusal<Config, Backend>(rows, format, workspace, has_projection_override);
        if (!reason) return {candidate, post_down ? Arithmetic::pretile_fp16_post_down : Arithmetic::pretile_fp16};
    }
    return {bind_pretile_schedule<Config, Backend>(schedule, rows, format, workspace, caps, prefill,
                                                   has_projection_override), Arithmetic::bf16};
}

#endif

template<class Config, class Backend, class A = grouped_microscaled::Args>
inline typename Backend::Status project_activated(unsigned layer, const A& args, typename Backend::Stream stream) {
    using weight::microscaled::MatrixFormat;
    if constexpr (activation_epilogue<Config, Backend>) {
        switch (Config::format(layer)) {
        case MatrixFormat::nvfp4:
            if constexpr (in_place_rows<A>)
                return Backend::template launch_activated_indirect<MatrixFormat::nvfp4>(args, stream);
            else return Backend::template launch_activated<MatrixFormat::nvfp4>(args, stream);
        case MatrixFormat::mxfp8:
            if constexpr (in_place_rows<A>)
                return Backend::template launch_activated_indirect<MatrixFormat::mxfp8>(args, stream);
            else return Backend::template launch_activated<MatrixFormat::mxfp8>(args, stream);
        case MatrixFormat::sp3:
            if constexpr (has_sp3<Config, Backend>) {
                if constexpr (in_place_rows<A>)
                    return Backend::template launch_activated_indirect<MatrixFormat::sp3>(args, stream);
                else return Backend::template launch_activated<MatrixFormat::sp3>(args, stream);
            }
            break;
        case MatrixFormat::affine4:
            if constexpr (has_affine4<Config, Backend>) {
                if constexpr (in_place_rows<A>)
                    return Backend::template launch_activated_indirect<MatrixFormat::affine4>(args, stream);
                else return Backend::template launch_activated<MatrixFormat::affine4>(args, stream);
            }
            break;
            default: break;
        }
    } else {
        (void)layer, (void)args, (void)stream;
    }
    return Backend::invalid_value;
}

struct Bf16Combine;

// A backend whose down stores the BF16 image of its sums for a combine that reads it, with the configuration's
// combine being grouped_rows::combine (the one combine_image reproduces bit for bit).
template<class Config, class Backend>
inline constexpr bool down_image = requires {
    Backend::template launch_image<weight::microscaled::MatrixFormat::nvfp4>;
    Backend::combine_image;
    requires std::is_same_v<typename Config::Combine, Bf16Combine>;
};

template<class Config, class Backend, class A>
inline typename Backend::Status project_image(unsigned layer, const A& args, typename Backend::Stream stream) {
    using weight::microscaled::MatrixFormat;
    if constexpr (down_image<Config, Backend>) {
        switch (Config::format(layer)) {
        case MatrixFormat::nvfp4: return Backend::template launch_image<MatrixFormat::nvfp4>(args, stream);
        case MatrixFormat::mxfp8: return Backend::template launch_image<MatrixFormat::mxfp8>(args, stream);
        case MatrixFormat::sp3:
            if constexpr (has_sp3<Config, Backend>) return Backend::template launch_image<MatrixFormat::sp3>(args, stream);
            break;
        case MatrixFormat::affine4:
            if constexpr (has_affine4<Config, Backend>) return Backend::template launch_image<MatrixFormat::affine4>(args, stream);
            break;
            default: break;
        }
    } else {
        (void)layer, (void)args, (void)stream;
    }
    return Backend::invalid_value;
}

struct HostPlan {
    unsigned physical_layer;
    unsigned rows;
    ExpertMajorPlan routes;
    std::vector<TileRows> gate_up;
    std::vector<TileRows> down;
};

// prepare() for a plan whose projections run in `form`: the small form also admits every expert matrix with
// grouped_microscaled::fits_small_matrix (prepare() itself is the BF16 tile's admission, unchanged).
template<class Config, class Backend>
inline HostPlan prepare_form(unsigned layer, unsigned rows, std::span<const std::uint32_t> experts,
                             std::span<const float> weights, std::span<const ExpertWeights> matrices,
                             Workspace workspace, grouped_microscaled::Form form) {
    using Projection = typename Config::Projection;
    const auto need = workspace_elements<Config>(rows);
    if (layer >= Config::layers || matrices.size() != Config::experts ||
        workspace.bf16.size() < need.bf16 || workspace.fp32.size() < need.fp32) {
        throw std::invalid_argument("grouped MoE: invalid layer, weights or workspace");
    }
    auto routes = build_expert_major_plan({rows, Config::top_k, Config::experts, 0, experts},
                                          weights, Backend::rows_per_tile);
    if (routes.tiles.size() > grouped_microscaled::kMaxTiles) {
        throw std::invalid_argument("grouped MoE: chunk exceeds the backend launch grid");
    }
    HostPlan plan{layer, rows, std::move(routes), {}, {}};
    plan.gate_up.reserve(plan.routes.tiles.size());
    plan.down.reserve(plan.routes.tiles.size());
    constexpr unsigned gate_width = 2U * Config::intermediate;
    for (const auto& tile : plan.routes.tiles) {
        const auto& matrix = matrices[tile.expert];
        const auto first = std::size_t{tile.first_assignment};
        const auto hidden_offset = first * Config::hidden;
        const TileRows gate_up{matrix.gate_up, workspace.bf16.data() + hidden_offset,
                               workspace.fp32.data() + first * gate_width,
                               Config::hidden, gate_width, tile.rows};
        const TileRows down{matrix.down, workspace.bf16.data() + first * Config::intermediate,
                            workspace.fp32.data() + hidden_offset, Config::intermediate, Config::hidden, tile.rows};
        if (!fits_tile<Config, Backend>(layer, Projection::gate_up, gate_up) ||
            !fits_tile<Config, Backend>(layer, Projection::down, down)) {
            throw std::invalid_argument("grouped MoE: incompatible expert descriptor");
        }
        if (form == grouped_microscaled::Form::small_f16 &&
            (!grouped_microscaled::fits_small_matrix(matrix.gate_up, Config::hidden, gate_width) ||
             !grouped_microscaled::fits_small_matrix(matrix.down, Config::intermediate, Config::hidden))) {
            throw std::invalid_argument("grouped MoE: expert descriptor not admitted for the small form");
        }
        plan.gate_up.push_back(gate_up);
        plan.down.push_back(down);
    }
    return plan;
}

template<class Config, class Backend>
inline HostPlan prepare(unsigned layer, unsigned rows, std::span<const std::uint32_t> experts,
                        std::span<const float> weights, std::span<const ExpertWeights> matrices,
                        Workspace workspace) {
    return prepare_form<Config, Backend>(layer, rows, experts, weights, matrices, workspace,
                                         grouped_microscaled::Form::bf16_tile);
}

struct DevicePlan {
    unsigned physical_layer;
    unsigned rows;
    std::span<const std::uint32_t> assignment_rows;
    std::span<const std::uint32_t> combine_rows;
    std::span<const float> assignment_weights;
    std::span<const TileRows> gate_up;
    std::span<const TileRows> down;
    const unsigned* tile_count = nullptr;
    const unsigned* failure = nullptr;
    grouped_microscaled::Decode decode = grouped_microscaled::Decode::reference;  // weight decode form of both projections
    // Activation operand class (FAST trait): a W4A4 class runs NVFP4 layers through the W4A4 tile when the backend has it;
    // Workspace::nvfp4 must hold the class's image (else enqueue refuses, invalid value, nothing enqueued); the caller
    // admits the expert matrices once (admit_w4a4) and passes bf16 for layers it did not admit. MXFP8 layers: BF16 tile.
    grouped_w4a4::Activations activations = grouped_w4a4::Activations::bf16;
    // Schedule of both BF16 projections (never changes bits): automatic = the backend's tall slab schedule where it fits.
    grouped_microscaled::Schedule schedule = grouped_microscaled::Schedule::automatic;
    // Rotated integer A4W4 operand class (FAST / TURBO trait, grouped-iu4a4-rot-v1): with the layer's images both projections
    // run on the backend's integer tile (Workspace::nvfp4 holds the activation images, grouped_iu4a4::act_bytes); a backend
    // without it, or images == nullptr: the tiles above.
    grouped_iu4a4::Selection iu4{};
    // Operand form of both projections (FAST trait, grouped_microscaled::Form): small_f16 needs a backend with the small
    // form (Backend::small_form) and BF16 activations; it runs gate-up without the activation epilogue. A row's bits are
    // the same at every plan row count, so a binder selects it per launch class, never per row count.
    grouped_microscaled::Form form = grouped_microscaled::Form::bf16_tile;
    // Per-projection scheduling from compatible measured W4A4 regimes.
    grouped_w4a4::Tile gate_up_tile{}, down_tile{};
    bool native_mxfp8 = false;
    bool block_scaled_decode = false;
    unsigned descriptor_rows = 0U;  // zero: backend default
};

// Load-time admission of the W4A4 operand class for one layer's experts (stage copies need 16-byte code rows and 8-byte scale
// rows; shapes need inputs % 128 and outputs % 128). Bit-changing (FAST): grouped-nvfp4-w4a4-f32-v1.
template<class Config>
inline bool admit_w4a4(unsigned layer, std::span<const ExpertWeights> matrices) {
    using weight::microscaled::MatrixFormat;
    if (layer >= Config::layers || Config::format(layer) != MatrixFormat::nvfp4 || matrices.size() != Config::experts)
        return false;
    constexpr unsigned gate_width = 2U * Config::intermediate;
    const auto fits = [](const weight::microscaled::PackedMatrix& w, unsigned inputs, unsigned outputs) {
        return w.rows == outputs && w.columns == inputs && outputs % grouped_w4a4::kTileOutputs == 0U &&
               inputs % grouped_w4a4::kInputBlock == 0U && w.codes && w.block_scales &&
               reinterpret_cast<std::uintptr_t>(w.codes) % 16U == 0U &&
               reinterpret_cast<std::uintptr_t>(w.block_scales) % 8U == 0U;
    };
    for (const auto& m : matrices)
        if (!fits(m.gate_up, Config::hidden, gate_width) || !fits(m.down, Config::intermediate, Config::hidden)) return false;
    return true;
}

// Load-time admission of native 68-byte/group symmetric INT4 g128 expert banks (strix/weight/formats/int4_g128.hpp):
// inputs and outputs follow the 128-element group boundary, rows are contiguous, and row blocks are 4-byte aligned.
// Shared by native FP32/TF32 int4_g128 prefill and A8 g32 int4_g128 IMMA/IU8 prefill.
template<class Config>
inline bool admit_int4_g128(unsigned layer, std::span<const ExpertWeights> matrices) {
    using weight::microscaled::MatrixFormat;
    using weight::microscaled::RowOrder;
    constexpr unsigned kGroup = 128U;
    if (layer >= Config::layers || Config::format(layer) != MatrixFormat::int4_g128 ||
        matrices.size() != Config::experts || Config::hidden == 0U || Config::intermediate == 0U ||
        Config::hidden % kGroup != 0U || Config::intermediate % kGroup != 0U)
        return false;
    constexpr unsigned gate_width = 2U * Config::intermediate;
    const auto fits = [](const weight::microscaled::PackedMatrix& w, unsigned inputs, unsigned outputs) {
        return w.rows == outputs && w.columns == inputs && w.row_order == RowOrder::contiguous &&
               w.codes != nullptr && reinterpret_cast<std::uintptr_t>(w.codes) % 4U == 0U;
    };
    for (const auto& m : matrices)
        if (!fits(m.gate_up, Config::hidden, gate_width) || !fits(m.down, Config::intermediate, Config::hidden))
            return false;
    return true;
}

// Minimum column multiple for a format admitted by the A8 g32 grouped prefill dispatcher (0 = not an A8 format).
[[nodiscard]] constexpr unsigned a8_block_columns(weight::microscaled::MatrixFormat format) noexcept {
    using F = weight::microscaled::MatrixFormat;
    switch (format) {
    case F::int4_g128: return 128U;
    case F::q4_k:
    case F::q5_k:
    case F::q6_k:
    case F::q2_k:
    case F::q3_k:
    case F::iq2_xxs:
    case F::iq2_s:
    case F::iq3_xxs:
    case F::iq3_s:
    case F::iq4_xs: return 256U;
    case F::q2_0: return 64U;
    case F::iq4_nl:
    case F::q4_0:
    case F::q5_0:
    case F::q5_1:
    case F::q8_0: return 32U;
    default: return 0U;
    }
}

// Load-time admission of the A8 g32 grouped prefill operand class for one layer's experts:
// admits K-quant / row-block banks (grouped-kquant-a8g32-v1) and native 68B/group int4_g128 banks
// (moe-int4-g128-a8g32-iu8-prefill-v1).
template<class Config>
inline bool admit_a8(unsigned layer, std::span<const ExpertWeights> matrices) {
    using weight::microscaled::MatrixFormat;
    using weight::microscaled::RowOrder;
    if (layer >= Config::layers || matrices.size() != Config::experts) return false;
    const auto format = Config::format(layer);
    if (format == MatrixFormat::int4_g128) return admit_int4_g128<Config>(layer, matrices);
    const unsigned block = a8_block_columns(format);
    if (block == 0U || Config::hidden == 0U || Config::intermediate == 0U ||
        Config::hidden % block != 0U || Config::intermediate % block != 0U)
        return false;
    constexpr unsigned gate_width = 2U * Config::intermediate;
    const auto fits = [](const weight::microscaled::PackedMatrix& w, unsigned inputs, unsigned outputs) {
        return w.rows == outputs && w.columns == inputs && w.row_order == RowOrder::contiguous &&
               w.codes != nullptr && reinterpret_cast<std::uintptr_t>(w.codes) % 16U == 0U;
    };
    for (const auto& m : matrices)
        if (!fits(m.gate_up, Config::hidden, gate_width) || !fits(m.down, Config::intermediate, Config::hidden))
            return false;
    return true;
}

// Dispatch family resolved for a prefill operand against the resident weight bank.
enum class PrefillPath : std::uint8_t {
    microscaled,   // incumbent microscaled (BF16 / NVFP4 W4A4 / MXFP8 / IU4) tile dispatcher
    a8_row_image,  // K-quant / row-block A8 g32 grouped prefill (grouped-kquant-a8g32-v1)
    int4_g128,     // native 68B/group symmetric INT4 g128 FP32/TF32 grouped prefill
    int4_g128_a8,  // 68B/group symmetric INT4 g128 A8 g32 grouped prefill (IMMA / IU8)
};

// Admit a resolved profile operand against the resident weight bank before
// publishing the kernel mode. Use the result only for prefill launches.
struct PrefillOperands {
    grouped_w4a4::Activations activations = grouped_w4a4::Activations::bf16;
    grouped_iu4a4::Selection iu4{};
    PrefillPath path = PrefillPath::microscaled;
};

[[nodiscard]] constexpr std::string_view prefill_operand_identity(const PrefillOperands& op) noexcept {
    switch (op.path) {
    case PrefillPath::int4_g128_a8: return "moe-int4-g128-a8g32-iu8-prefill-v1";
    case PrefillPath::int4_g128: return "grouped-int4-g128-f32-v1";
    case PrefillPath::a8_row_image: return "grouped-kquant-a8g32-v1";
    case PrefillPath::microscaled:
        if (op.iu4.images != nullptr) return "grouped-iu4a4-rot-v1";
        if (op.activations == grouped_w4a4::Activations::nvfp4) return "grouped-nvfp4-w4a4-f32-v1";
        return "v1";
    }
    return {};
}

template<class Config, class Backend>
[[nodiscard]] inline std::optional<PrefillOperands> bind_prefill_operands(
    profile::moe_prefill::Selection selection, unsigned layer, std::span<const ExpertWeights> matrices,
    const grouped_iu4a4::LayerImages* rotated = nullptr) {
    using A = grouped_w4a4::Activations;
    using O = profile::moe_prefill::Operand;
    using F = weight::microscaled::MatrixFormat;
    switch (selection.operand) {
    case O::incumbent:
        if (layer < Config::layers && Config::format(layer) == F::int4_g128) {
            if constexpr (has_int4_g128<Backend>) {
                if (admit_int4_g128<Config>(layer, matrices))
                    return PrefillOperands{A::bf16, {}, PrefillPath::int4_g128};
            }
            return std::nullopt;
        }
        return PrefillOperands{};
    case O::nvfp4:
        if constexpr (requires { &Backend::launch_w4a4; }) {
            if (admit_w4a4<Config>(layer, matrices)) return PrefillOperands{A::nvfp4, {}, PrefillPath::microscaled};
        }
        break;
    case O::iu4:
        if constexpr (requires { &Backend::launch_iu4a4; Config::Activation::gate_cap; Config::Activation::up_cap; }) {
            if (rotated && layer < Config::layers && matrices.size() == Config::experts &&
                Config::hidden % grouped_iu4a4::kInputBlock == 0U &&
                Config::intermediate % grouped_iu4a4::kInputBlock == 0U)
                return PrefillOperands{A::bf16, {rotated}, PrefillPath::microscaled};
        }
        break;
    case O::a8:
        if (layer < Config::layers && Config::format(layer) == F::int4_g128) {
            if constexpr (has_int4_g128<Backend> && has_a8<Backend>) {
                if (admit_int4_g128<Config>(layer, matrices))
                    return PrefillOperands{A::bf16, {}, PrefillPath::int4_g128_a8};
            }
            break;
        }
        if constexpr (has_a8<Backend>) {
            if (admit_a8<Config>(layer, matrices))
                return PrefillOperands{A::bf16, {}, PrefillPath::a8_row_image};
        }
        break;
    }
    return std::nullopt;
}

template<class Config>
inline bool admit_mxfp8(unsigned layer, std::span<const ExpertWeights> matrices) {
    using weight::microscaled::MatrixFormat;
    if (layer >= Config::layers || Config::format(layer) != MatrixFormat::mxfp8 || matrices.size() != Config::experts ||
        Config::intermediate % grouped_w4a4::kInputBlock != 0U)
        return false;
    for (const auto& m : matrices)
        if (!grouped_w4a4::fits_mxfp8_matrix(m.gate_up, Config::hidden, 2U * Config::intermediate) ||
            !grouped_w4a4::fits_mxfp8_matrix(m.down, Config::intermediate, Config::hidden))
            return false;
    return true;
}

// One admission predicate for the block-scaled decode image (every bind site: the explicit switch and the W4A4 class gate of
// a model). Returns the refusal, or nullptr when the image may bind.
struct BlockScaledDecodeRequest {
    bool capability = false;          // lowprec block-scaled decode capability and a native image
    bool wide_grouped = false;        // a wide grouped decode override is bound
    bool route_prune = false;         // routed-expert pruning is bound
    bool integer_decode = false;      // an integer MoE decode override is active
};
[[nodiscard]] constexpr const char* block_scaled_decode_refusal(BlockScaledDecodeRequest r) noexcept {
    if (!r.capability) return "block-scaled decode requires a native SM120 image";
    if (r.wide_grouped || r.route_prune || r.integer_decode)
        return "block-scaled decode cannot combine with a decode MoE override";
    return nullptr;
}

template <unsigned Layers>
struct BlockScaledDecodeBinding {
    std::array<grouped_w4a4::Activations, Layers> operands{};
    // Layer admitted for the small-M plan-driven bodies (expert_small_m): every NVFP4 W4A4 layer; MXFP8 layers whose expert
    // matrices keep the contiguous row order (the MXFP8 small-M body reads rows in order).
    std::array<bool, Layers> small_m_ready{};
    std::size_t workspace_bytes = 0U;
    unsigned nvfp4_layers = 0U, mxfp8_layers = 0U;
};

// Pick a row panel (16 / 64 / 128) from the mean routed rows per expert times `headroom`. The device CSR
// splits each expert's actual count into panels of this height, so dispatch
// needs one row slice per descriptor regardless of how hot an expert is.
// A narrow reservation can lift the panel height without reallocating.
constexpr unsigned panel_descriptor_rows(unsigned rows, unsigned top_k, unsigned experts,
                                         unsigned capacity, unsigned incumbent, unsigned headroom = 1U) {
    if (rows == 0U || top_k == 0U || experts == 0U || headroom == 0U) return incumbent;
    const auto mean = 1U + (std::uint64_t{rows} * top_k - 1U) / experts;
    const auto want = std::min<std::uint64_t>(rows, mean * headroom);
    unsigned panel = grouped_w4a4::decode_tile_rows(static_cast<unsigned>(want));
    while (panel < std::min(incumbent, grouped_w4a4::kTileRows) &&
           device_grouped::tile_bound(rows, top_k, experts, panel) > capacity)
        panel = grouped_w4a4::decode_tile_rows(panel + 1U);
    return std::min(panel, incumbent);
}

// Block-scaled (W4A4 / MXFP8) decode: the panel of the mean itself.
constexpr unsigned block_scaled_descriptor_rows(unsigned rows, unsigned top_k, unsigned experts,
                                                unsigned capacity, unsigned incumbent) {
    return panel_descriptor_rows(rows, top_k, experts, capacity, incumbent);
}

// BF16 tile panel (backend trait `bf16_panel`, CUDA): the same rule with 4x the mean, so an expert's run fits one panel
// almost always (no duplicated weight bytes) while 1..64 routed rows of top-8 over 128 experts take the 16-row decode body
// instead of a 64-row tall CTA holding ~4 live rows. The incumbent cut is min(rows, Backend::rows_per_tile). Bits: an
// output element is one thread's MMA chain over K in ascending order; tile, slice and form do not enter
// (grouped_w4a4::kMaxTileRows note), so the FAST identity is unchanged and does not depend on the live width.
inline constexpr unsigned kBf16PanelHeadroom = 4U;
constexpr unsigned bf16_panel_descriptor_rows(unsigned rows, unsigned top_k, unsigned experts,
                                              unsigned capacity, unsigned incumbent) {
    return panel_descriptor_rows(rows, top_k, experts, capacity, incumbent, kBf16PanelHeadroom);
}

// Process switch STRIX_CUDA_MOE_BF16_PANEL (default off; exactly "1" binds). Read once; one startup receipt when bound.
inline constexpr const char* kBf16PanelControl = "STRIX_CUDA_MOE_BF16_PANEL";
constexpr bool bf16_panel_requested(const char* text) noexcept {
    return text != nullptr && text[0] == '1' && text[1] == '\0';
}
inline bool bf16_panel_requested() {
    static const bool on = [] {
        const bool bound = bf16_panel_requested(envcfg::text(kBf16PanelControl));
        if (bound)
            std::fprintf(stderr, "strix-moe-bf16-panel/v1 switch=1 rule=panel(min(rows,%u*ceil(rows*top_k/experts)))"
                         " panels=16/64/128 scope=cuda-fast-decode-verify identity=unchanged\n", kBf16PanelHeadroom);
        return bound;
    }();
    return on;
}

// Bind the resident banks once. The binder provides the stored format and
// matrices for each physical layer, including any load-time pack substitution.
template <class Config, class Banks, class Format>
[[nodiscard]] inline BlockScaledDecodeBinding<Config::layers> bind_block_scaled_decode(
    lowprec::BlockScaledDecodeCapability caps, unsigned rows, Banks bank, Format stored_format) {
    using A = grouped_w4a4::Activations;
    using MatrixFormat = weight::microscaled::MatrixFormat;
    BlockScaledDecodeBinding<Config::layers> result;
    for (unsigned layer = 0; layer < Config::layers; ++layer) {
        const auto format = Config::format(layer);
        if (!caps.admits(format) || format != stored_format(layer)) continue;
        const auto matrices = bank(layer);
        if (format == MatrixFormat::mxfp8 && admit_mxfp8<Config>(layer, matrices)) {
            result.operands[layer] = A::mxfp8;
            ++result.mxfp8_layers;
            result.small_m_ready[layer] = std::all_of(matrices.begin(), matrices.end(), [](const ExpertWeights& m) {
                return m.gate_up.row_order == weight::microscaled::RowOrder::contiguous &&
                       m.down.row_order == weight::microscaled::RowOrder::contiguous;
            });
        } else if (format == MatrixFormat::nvfp4 && admit_w4a4<Config>(layer, matrices)) {
            result.operands[layer] = A::nvfp4;
            ++result.nvfp4_layers;
            result.small_m_ready[layer] = true;
        }
    }
    if (result.nvfp4_layers != 0U) result.workspace_bytes = workspace_requirement<Config>(rows, A::nvfp4).nvfp4;
    if (result.mxfp8_layers != 0U)
        result.workspace_bytes = std::max(result.workspace_bytes, workspace_requirement<Config>(rows, A::mxfp8).nvfp4);
    return result;
}

inline bool block_scaled_trace_enabled() {
    static const bool trace = ::strix::env_flag_default_off("STRIX_CUDA_MOE_BLOCK_SCALED_TRACE");
    return trace;
}

inline void trace_incumbent_decode(unsigned layer, unsigned rows, bool packed) {
    if (block_scaled_trace_enabled())
        std::fprintf(stderr, "strix-moe-block-scaled-plan layer=%u rows=%u adaptive=inactive dispatch=%s\n",
                     layer, rows, packed ? "packed" : "grouped");
}

// Load-time admission of the small form (grouped_microscaled::Form::small_f16) for one layer's experts: both banks
// (gate-up and down) of every expert pass fits_small_matrix (shape, 16-byte codes, 4-byte aligned scale plane). A
// caller that uploads its own descriptors (enqueue with DevicePlan::form = small_f16) admits them here or through
// prepare_form(..., Form::small_f16). The resident dispatcher takes separate host metadata for this admission.
template<class Config>
inline bool admit_small(unsigned layer, std::span<const ExpertWeights> matrices) {
    if (layer >= Config::layers || matrices.size() != Config::experts) return false;
    constexpr unsigned gate_width = 2U * Config::intermediate;
    for (const auto& m : matrices)
        if (!grouped_microscaled::fits_small_matrix(m.gate_up, Config::hidden, gate_width) ||
            !grouped_microscaled::fits_small_matrix(m.down, Config::intermediate, Config::hidden)) return false;
    return true;
}

struct RouteBuffers {
    std::span<unsigned> ids, status, scratch;
    std::span<float> weights;
};

enum class LogitExtent { exact, at_least };

template<class Config, class Backend>
inline bool prepare_resident(unsigned layer, unsigned rows, RouteBuffers route,
                             std::span<const ExpertWeights> matrices, device_grouped::CsrTables csr,
                             device_grouped::Output out, Workspace workspace, device_grouped::Args& args,
                             unsigned descriptor_rows = Backend::rows_per_tile) {
    if (layer >= Config::layers || rows == 0U || rows > std::min(Config::max_rows, 65535U) ||
        matrices.size() != Config::experts) return false;
    const device_grouped::Args candidate{
        route.ids.data(), route.weights.data(), route.status.data(), rows, Config::top_k, Config::experts,
        descriptor_rows, matrices.data(), csr, out,
        {workspace.bf16.data(), workspace.fp32.data(), Config::hidden, Config::intermediate},
    };
    if (!device_grouped::fits(candidate)) return false;
    const auto assignments = std::size_t{rows} * Config::top_k;
    const auto need = workspace_elements<Config>(rows);
    if (route.ids.size() < assignments || route.status.size() < rows || route.weights.size() < assignments ||
        workspace.bf16.size() < need.bf16 || workspace.fp32.size() < need.fp32) return false;
    args = candidate;
    return true;
}

namespace detail {

template<class Backend>
inline typename Backend::Status block_scaled_status(
    bool selected, unsigned layer, unsigned rows, grouped_w4a4::Activations operands,
    const char* stage, typename Backend::Status status) {
    if (selected && status != Backend::success) {
        std::string reason = std::string(stage) + ": ";
        if constexpr (requires { Backend::status_message(status); }) reason += Backend::status_message(status);
        else reason += "backend status " + std::to_string(static_cast<int>(status));
        profile::record_decline({std::string(lowprec::kBlockScaledDecodeIdentity), grouped_w4a4::identity(operands), "failed",
            profile::DeclineOrigin::backend, "layer=" + std::to_string(layer) + " rows=" + std::to_string(rows),
            std::move(reason)}, std::cerr);
    }
    return status;
}

struct Visit {
    WorkspaceElements need;
    unsigned assignments;
    grouped_microscaled::Args gate_up, down;
    grouped_w4a4::Args mx_gate_up{}, mx_down{};
    bool token_image_ready = false;
    unsigned* down_arrivals{};
    unsigned* image_arrivals{};  // Short-WMMA image down with the combine epilogue (one zeroed word per panel).
};

// Admit the whole visit before any submission. The resident path also does this before routing and planning.
template<class Config, class Backend>
inline bool preflight_visit(
    const DevicePlan& plan, std::span<const float> input, std::span<float> output,
    Workspace workspace, Visit& visit) {
    const auto need = workspace_requirement<Config>(plan.rows);
    if (need.bf16 == 0U) return false;
    const unsigned assignments = plan.rows * Config::top_k;
    const auto row_elements = std::size_t{plan.rows} * Config::hidden;
    if (plan.physical_layer >= Config::layers || input.size() < row_elements || output.size() < row_elements ||
        workspace.bf16.size() < need.bf16 || workspace.fp32.size() < need.fp32 ||
        plan.activations == grouped_w4a4::Activations::mxfp8_r2 ||
        plan.assignment_rows.size() != assignments || plan.combine_rows.size() != assignments ||
        plan.assignment_weights.size() != assignments || plan.gate_up.size() != plan.down.size() ||
        plan.gate_up.empty() || plan.gate_up.size() > grouped_microscaled::kMaxTiles) return false;

    constexpr unsigned gate_width = 2U * Config::intermediate;
    const auto tiles = static_cast<unsigned>(plan.gate_up.size());
    const unsigned descriptor_rows = plan.descriptor_rows ? plan.descriptor_rows : Backend::rows_per_tile;
    const unsigned max_tile_rows = std::min(plan.rows, descriptor_rows);
    grouped_microscaled::Args gate_up{plan.gate_up.data(), tiles, Config::hidden, gate_width,
                                     plan.tile_count, plan.failure, max_tile_rows};
    grouped_microscaled::Args down{plan.down.data(), tiles, Config::intermediate, Config::hidden,
                                  plan.tile_count, plan.failure, max_tile_rows};
    gate_up.mean_tile_rows = down.mean_tile_rows = (assignments + Config::experts - 1U) / Config::experts;
    gate_up.decode = down.decode = plan.decode;
    gate_up.schedule = down.schedule = plan.schedule;
    gate_up.form = down.form = plan.form;
    if (plan.form != grouped_microscaled::Form::bf16_tile) {
        if constexpr (!requires { Backend::small_form; }) return false;
        if (plan.activations != grouped_w4a4::Activations::bf16 || plan.iu4.images) return false;
        if (!grouped_microscaled::fits_small(gate_up) || !grouped_microscaled::fits_small(down))
            return false;
    }
    if (plan.schedule == grouped_microscaled::Schedule::register_decode ||
        plan.schedule == grouped_microscaled::Schedule::histogram) {
        if constexpr (!requires { Backend::register_decode; }) return false;
        using Format = weight::microscaled::MatrixFormat;  // MSVC: no using-enum through the alias in templates
        const auto format = Config::format(plan.physical_layer);
        if ((format != Format::nvfp4 && format != Format::mxfp8) || plan.activations != grouped_w4a4::Activations::bf16 ||
            plan.iu4.images || plan.native_mxfp8 || plan.block_scaled_decode) return false;
    }
    if (!Backend::fits(gate_up) || !Backend::fits(down)) return false;
    if constexpr (requires { Backend::token_rows; })
        if (reinterpret_cast<std::uintptr_t>(workspace.bf16.data()) % 16U != 0U) return false;
    visit = {need, assignments, gate_up, down};
    if (plan.activations == grouped_w4a4::Activations::mxfp8) {
        if constexpr (requires { Backend::quantize_mxfp8; Config::Activation::gate_cap; Config::Activation::up_cap; }) {
            // Decode also binds this image for a single row. The prefill
            // profile retains its existing two-row admission.
            if ((!plan.block_scaled_decode && plan.rows < 2U) || plan.rows > 65535U ||
                Config::format(plan.physical_layer) != weight::microscaled::MatrixFormat::mxfp8 ||
                !nvfp4_image_fits<Config>(workspace.nvfp4, plan.rows, plan.activations))
                return false;
            auto* base = workspace.nvfp4.data();
            const auto tokens = grouped_w4a4::make_mxfp8_image(base, plan.rows, Config::hidden);
            const auto down_offset = grouped_w4a4::mxfp8_layout(plan.rows, Config::hidden).bytes;
            const auto activated = grouped_w4a4::make_mxfp8_image(base + down_offset, assignments, Config::intermediate);
            gate_up.gate_cap = Config::Activation::gate_cap;
            gate_up.up_cap = Config::Activation::up_cap;
            visit.mx_gate_up = {gate_up, workspace.bf16.data(), tokens, plan.assignment_rows.data(), 1U, {}, activated};
            visit.mx_down = {down, workspace.bf16.data(), activated};
            visit.mx_gate_up.adaptive_decode_rows = visit.mx_down.adaptive_decode_rows = plan.block_scaled_decode;
            return grouped_w4a4::fits_mxfp8(visit.mx_gate_up) && grouped_w4a4::fits_mxfp8(visit.mx_down);
        } else {
            return false;
        }
    }
    return true;
}

// Small-M plan-driven decode / verify launch (moe_core/expert_small_m.hpp): plan + map + gate-up on the backend, the
// configuration's activation over the padded sorted rows unless the gate-up epilogue stored it, down, then the shared combine
// over the arena's combine rows, route weights and FP32 down rows.
template<class Config, class Backend>
inline typename Backend::Status enqueue_small_m(const DevicePlan& plan, std::span<const float> input,
                                                std::span<float> output, const Workspace& workspace,
                                                std::span<const unsigned> ids, std::span<const ExpertWeights> matrices,
                                                expert_gemm::Body body, typename Backend::Stream stream) {
    static_assert(sizeof(ExpertWeights) == 2U * sizeof(weight::microscaled::PackedMatrix), "ExpertWeights = {gate_up, down}");
    const bool mx = Config::format(plan.physical_layer) == weight::microscaled::MatrixFormat::mxfp8;
    const auto rule = mx ? grouped_w4a4::ScaleRule::nearest : grouped_w4a4::scale_rule(plan.activations);
    float gate_cap = 0.0F, up_cap = 0.0F;  // the softcapped SwiGLU caps of the configuration (0: another form)
    if constexpr (requires { Config::Activation::form; Config::Activation::gate_cap; Config::Activation::up_cap; }) {
        if constexpr (Config::Activation::form == expert_activation::Form::softcapped_swiglu) {
            if (expert_activation::fits_form(expert_activation::Form::softcapped_swiglu, Config::Activation::gate_cap,
                                             Config::Activation::up_cap)) {
                gate_cap = Config::Activation::gate_cap;
                up_cap = Config::Activation::up_cap;
            }
        }
    }
    // Fused-body form admission (expert_small_m::fused_decline) before anything is enqueued: a form the fused body does not
    // implement runs the split small-M body of the same plan. The decline is recorded once per reason and instantiation in
    // the process decline log, and only when the split body is admitted too (otherwise the launch is refused below).
    bool fused_body = body == expert_gemm::Body::grouped_fused;
    auto decline = expert_small_m::FusedDecline::none;
    if (fused_body) {
        constexpr bool has_fused = requires { Backend::small_m_fused; };
        const bool arena_fits = workspace.small_m.arena.size() >=
            expert_small_m::layout(plan.rows, Config::top_k, Config::experts, Config::hidden, Config::intermediate, true).bytes;
        decline = expert_small_m::fused_decline(
            {has_fused, std::is_same_v<typename Config::Combine, Bf16Combine>, mx, gate_cap, up_cap, rule, arena_fits});
        fused_body = decline == expert_small_m::FusedDecline::none;
    }
    const auto l = expert_small_m::layout(plan.rows, Config::top_k, Config::experts, Config::hidden, Config::intermediate,
                                            fused_body);
    if (workspace.small_m.arena.size() < l.bytes || matrices.size() != Config::experts) return Backend::invalid_value;
    if (decline != expert_small_m::FusedDecline::none) {
        static std::array<std::atomic<bool>, expert_small_m::kFusedDeclines> noted{};
        if (!noted[static_cast<std::size_t>(decline)].exchange(true, std::memory_order_relaxed))
            profile::record_decline({std::string(expert_gemm::kOverrideEnv), "fused",
                                     std::string(expert_gemm::name(mx ? expert_gemm::Body::grouped_mxfp8
                                                                      : expert_gemm::Body::grouped_w4a4)),
                                     profile::DeclineOrigin::backend, {},
                                     expert_small_m::fused_decline_reason(decline)}, std::cerr);
    }
    auto* const arena = workspace.small_m.arena.data();
    typename Backend::SmallMArgs a{mx, ids.data(), plan.rows, Config::top_k, Config::experts, Config::hidden,
                                   Config::intermediate, plan.combine_rows.data(), plan.assignment_weights.data(),
                                   plan.failure, &matrices.data()->gate_up, arena, input.data(),
                                   mx ? nullptr : workspace.nvfp4.data(), rule};
    // Both split epilogues need the validated caps. The backend admits the MXFP8 quantizer only
    // when the gate-up tile owns complete scale blocks and its explicit policy is enabled.
    a.gate_cap = gate_cap;
    a.up_cap = up_cap;
    if (fused_body) {
        // Admitted above: a refusal from here on (invalid input, or a launch error after the prologue was enqueued) is a
        // step error, never a fallback, since the fused body may already have written the arena.
        if constexpr (requires { Backend::small_m_fused; }) return Backend::small_m_fused(a, output.data(), stream);
        else return Backend::invalid_value;
    }
    auto* const fp32 = reinterpret_cast<float*>(arena + l.fp32);
    auto* const bf16 = reinterpret_cast<std::uint16_t*>(arena + l.bf16);
    bool fused = false;
    auto status = Backend::small_m_gate(a, &fused, stream);
    if (status != Backend::success) return status;
    if (!fused) {
        status = Config::Activation::launch({fp32, bf16, l.plan.rows, Config::intermediate, 2U * Config::intermediate,
                                            Config::intermediate, plan.failure}, stream);
        if (status != Backend::success) return status;
    }
    status = Backend::small_m_down(a, stream);
    if (status != Backend::success) return status;
    return launch_combine<Config>(
                {fp32, Config::hidden, reinterpret_cast<const std::uint32_t*>(arena + l.combine_rows),
                                    reinterpret_cast<const float*>(arena + l.weights), plan.rows, Config::top_k,
                                    Config::hidden, output.data(), Config::hidden, plan.failure}, workspace, stream);
}

template<class Config, class Backend>
inline typename Backend::Status enqueue_visit(
    const DevicePlan& plan, std::span<const float> input, std::span<float> output,
    Workspace workspace, const Visit& visit, typename Backend::Stream stream,
    [[maybe_unused]] const unsigned* offsets = nullptr) {
    const auto& [need, assignments, gate_up, down, mx_gate_up, mx_down, token_image_ready, down_arrivals,
                 image_arrivals] = visit;
    (void)down_arrivals;
    (void)image_arrivals;
    constexpr unsigned gate_width = 2U * Config::intermediate;
    [[maybe_unused]] const auto status_at = [&](const char* stage, typename Backend::Status status) {
        return block_scaled_status<Backend>(plan.block_scaled_decode, plan.physical_layer, plan.rows,
                                             plan.activations, stage, status);
    };
    if (workspace.calibration &&
        (!offsets || plan.iu4.images || plan.activations != grouped_w4a4::Activations::bf16 ||
         plan.form != grouped_microscaled::Form::bf16_tile || plan.native_mxfp8))
        return Backend::invalid_value;
    // A backend whose gate-up reads token rows in place writes the rows x hidden BF16 image of the token rows at
    // workspace.bf16 (the base the plan's gathered addresses are relative to) instead of top_k gathered copies; each
    // tile row then reads bf16_encode of the FP32 element the gather would have copied (same operand bits).
    constexpr bool in_place = requires { Backend::token_rows; };
    [[maybe_unused]] const auto rows_in_place = [&](const grouped_microscaled::Args& args) {
        grouped_microscaled::IndirectArgs indirect{args, plan.assignment_rows.data(), workspace.bf16.data()};
        return indirect;
    };
    typename Backend::Status status;
    if constexpr (requires { &Backend::launch_iu4a4; Config::Activation::gate_cap; Config::Activation::up_cap; }) {
        if (plan.iu4.images) {
            status = Backend::launch_iu4a4({input.data(), plan.rows, assignments, Config::hidden, Config::intermediate,
                                            plan.assignment_rows.data(), plan.gate_up.data(), plan.down.data(), gate_up.count,
                                            gate_up.max_tile_rows, plan.tile_count, plan.failure, workspace.bf16.data(),
                                            workspace.fp32.data(), workspace.nvfp4.data(), workspace.nvfp4.size(),
                                            plan.iu4.images, Config::Activation::gate_cap, Config::Activation::up_cap,
                                            // verdict word = the plan's failure word (device memory the planner
                                            // writes): the pass's validation launch sets it before any compute launch
                                            // reads it; the combine skips and the caller's failure check fails
                                            const_cast<unsigned*>(plan.failure),
                                            // down rows in assignment order: the combine's input rows
                                            workspace.fp32.data()},
                                           stream);
            if (status != Backend::success) return status;
            return launch_combine<Config>(
                {workspace.fp32.data(), Config::hidden, plan.combine_rows.data(), plan.assignment_weights.data(),
                 plan.rows, Config::top_k, Config::hidden, output.data(), Config::hidden, plan.failure}, workspace, stream);
        }
    }
    if constexpr (requires { Backend::quantize_mxfp8; }) {
        if (plan.activations == grouped_w4a4::Activations::mxfp8) {
            status = Backend::quantize_mxfp8({input.data(), Config::hidden, nullptr, plan.rows, Config::hidden,
                                            mx_gate_up.input, plan.failure}, stream);
            if (status != Backend::success) return status_at("MXFP8 token quantization", status);
            status = Backend::launch_mxfp8_image(mx_gate_up, stream);
            if (status != Backend::success) return status_at("MXFP8 gate-up projection", status);
            status = Backend::launch_mxfp8_image(mx_down, stream);
            if (status != Backend::success) return status_at("MXFP8 down projection", status);
            if (block_scaled_trace_enabled()) {
                for (const char* projection : {"gate-up", "down"})
                    std::fprintf(stderr, "strix-moe-native-projection/v1 layer=%u rows=%u "
                                 "body=grouped-mxfp8-csr-f32-v1 projection=%s\n",
                                 plan.physical_layer, plan.rows, projection);
            }
            return status_at("expert combine", launch_combine<Config>(
                {workspace.fp32.data(), Config::hidden, plan.combine_rows.data(), plan.assignment_weights.data(),
                 plan.rows, Config::top_k, Config::hidden, output.data(), Config::hidden, plan.failure}, workspace, stream));
        }
    }
    if constexpr (requires { &Backend::launch_w4a4; }) {
        // FAST W4A4 operand class: quantise each projection input once (the FP32 token rows once per token, then
        // the BF16 activation rows) with the class's scale rule, run the projection(s) of the class on the block-scaled FP4
        // tile (nvfp4_mse_gate_up: the down projection reads the BF16 activation rows as the bf16 class does); plan, tiles
        // and outputs unchanged.
        if (grouped_w4a4::w4a4_gate_up(plan.activations) &&
            Config::format(plan.physical_layer) == weight::microscaled::MatrixFormat::nvfp4) {
            // A selected W4A4 class on an NVFP4 layer binds or is refused before any work is enqueued: a workspace that
            // cannot hold the class's image (a two-term class on a one-term reservation, say) never runs the BF16 tile
            // under the class's name. MXFP8 layers take the deliberate BF16 route below.
            if (!nvfp4_image_fits<Config>(workspace.nvfp4, plan.rows, plan.activations))
                return status_at("NVFP4 activation workspace size or alignment", Backend::invalid_value);
            if (!grouped_w4a4::valid_tile(plan.gate_up_tile) || gate_width % plan.gate_up_tile.outputs != 0U ||
                (grouped_w4a4::w4a4_down(plan.activations) &&
                 (!grouped_w4a4::valid_tile(plan.down_tile) || Config::hidden % plan.down_tile.outputs != 0U)))
                return status_at("NVFP4 tile geometry", Backend::invalid_value);
            const auto rule = grouped_w4a4::scale_rule(plan.activations);
            // Token image: each token row is quantised once (plan.rows <= assignments rows, so the class's image bytes hold
            // it) and the gate/up projection reads it through the assignment -> token map; the rows of a token's
            // assignments are equal, so the image rows they read are the ones a per-assignment image would hold.
            const unsigned gate_up_terms = grouped_w4a4::terms_gate_up(plan.activations);
            const auto hidden_image = grouped_w4a4::make_image(workspace.nvfp4.data(), plan.rows, Config::hidden, gate_up_terms);
            status = Backend::quantize_w4a4(grouped_w4a4::QuantizeArgs<float>{input.data(), Config::hidden, nullptr,
                                                plan.rows, Config::hidden, hidden_image, plan.failure, gate_up_terms},
                                            stream, rule);
            if (status != Backend::success) return status_at("NVFP4 token quantization", status);
            grouped_w4a4::Args gate_args{gate_up, workspace.bf16.data(), hidden_image, plan.assignment_rows.data(),
                                        gate_up_terms, plan.gate_up_tile, {}, plan.block_scaled_decode};
            if constexpr (requires { Config::Activation::form; Config::Activation::gate_cap; Config::Activation::up_cap; }) {
                if (Config::Activation::form == expert_activation::Form::softcapped_swiglu &&
                    plan.block_scaled_decode && plan.activations == grouped_w4a4::Activations::nvfp4 &&
                    grouped_w4a4::fused_gate_tile(plan.gate_up_tile) &&
                    expert_activation::fits_form(expert_activation::Form::softcapped_swiglu,
                                                 Config::Activation::gate_cap, Config::Activation::up_cap)) {
                    gate_args.tiles.gate_cap = Config::Activation::gate_cap;
                    gate_args.tiles.up_cap = Config::Activation::up_cap;
                    gate_args.tiles.rebase_to = workspace.bf16.data();
                    gate_args.store_bf16_activation = true;
                }
            }
            status = Backend::launch_w4a4(gate_args, stream);
            if (status != Backend::success) return status_at("NVFP4 gate-up projection", status);
            if (!gate_args.store_bf16_activation) {
                status = Config::Activation::launch({workspace.fp32.data(), workspace.bf16.data(), assignments,
                                                    Config::intermediate, gate_width, Config::intermediate, plan.failure,
                                                    expert_activation::Form::softcapped_swiglu,
                                                    release_tall_pdl<Backend>()}, stream);
                if (status != Backend::success) return status_at("BF16 expert activation", status);
            }
            if (!grouped_w4a4::w4a4_down(plan.activations)) {
                status = project<Config, Backend>(plan.physical_layer, down, stream);
                if (status != Backend::success) return status_at("BF16 down projection", status);
                return status_at("expert combine", launch_combine<Config>(
                {workspace.fp32.data(), Config::hidden, plan.combine_rows.data(), plan.assignment_weights.data(),
                     plan.rows, Config::top_k, Config::hidden, output.data(), Config::hidden, plan.failure}, workspace, stream));
            }
            const unsigned down_terms = grouped_w4a4::terms_down(plan.activations);
            const auto inner_image =
                grouped_w4a4::make_image(workspace.nvfp4.data(), assignments, Config::intermediate, down_terms);
            status = Backend::quantize_w4a4(grouped_w4a4::QuantizeArgs<std::uint16_t>{workspace.bf16.data(),
                                                Config::intermediate, nullptr, assignments, Config::intermediate,
                                                inner_image, plan.failure, down_terms}, stream, rule);
            if (status != Backend::success) return status_at("NVFP4 activation quantization", status);
            status = Backend::launch_w4a4({down, workspace.bf16.data(), inner_image, nullptr, down_terms, plan.down_tile, {},
                                          plan.block_scaled_decode}, stream);
            if (status != Backend::success) return status_at("NVFP4 down projection", status);
            return status_at("expert combine", launch_combine<Config>(
                {workspace.fp32.data(), Config::hidden, plan.combine_rows.data(), plan.assignment_weights.data(),
                 plan.rows, Config::top_k, Config::hidden, output.data(), Config::hidden, plan.failure}, workspace, stream));
        }
    }
    [[maybe_unused]] bool native_mxfp8 = false;
    if constexpr (requires { Backend::launch_mxfp8; }) {
        native_mxfp8 = plan.native_mxfp8 && plan.rows >= grouped_mxfp8::kRows &&
                       Config::format(plan.physical_layer) == weight::microscaled::MatrixFormat::mxfp8 &&
                       plan.form == grouped_microscaled::Form::bf16_tile && grouped_mxfp8::fits(gate_up) &&
                       grouped_mxfp8::fits(down) && Backend::native_mxfp8_supported();
    }
    const auto project_rows = [&](const grouped_microscaled::Args& args) {
        if constexpr (requires { Backend::launch_mxfp8; }) {
            if (native_mxfp8) return Backend::launch_mxfp8(args, stream);
        }
        return project<Config, Backend>(plan.physical_layer, args, stream);
    };
    // Site gather_gate_up: the gate-up tile gathers (decided here, before the gather launch it replaces). Only the
    // plain BF16 chain below takes it: no activation epilogue (its gate-up stores through a rebase), no calibration
    // (it records the gathered image), no native MXFP8 form.
    bool gathered = false;
    [[maybe_unused]] const grouped_microscaled::GatheredGateUp token_source{
        input.data(), Config::hidden, plan.assignment_rows.data(), workspace.bf16.data()};
    if constexpr (!in_place && requires {
                      Backend::template launch_gathered_gate_up<weight::microscaled::MatrixFormat::nvfp4>;
                      Backend::activated_down_rows; }) {
        using weight::microscaled::MatrixFormat;
        const auto format = Config::format(plan.physical_layer);
        bool rebased_epilogue = false;
        if constexpr (activation_epilogue<Config, Backend>)
            rebased_epilogue = plan.form == grouped_microscaled::Form::bf16_tile &&
                               workspace.activation.size() >= need.activation &&
                               reinterpret_cast<std::uintptr_t>(workspace.activation.data()) % 16U == 0U;
        gathered = workspace.gather_prologue && !workspace.calibration && !native_mxfp8 && !rebased_epilogue &&
                   (format == MatrixFormat::nvfp4 || format == MatrixFormat::mxfp8) &&
                   grouped_microscaled::gathered_gate_up_admits(gate_up, token_source, Backend::activated_down_rows,
                                                                Backend::activated_down_outputs);
    }
    if constexpr (in_place) {
        status = token_image_ready ? Backend::success :
            Backend::token_rows({input.data(), Config::hidden, nullptr, plan.rows, Config::hidden,
                                 workspace.bf16.data(), Config::hidden, plan.failure}, stream);
    } else if (gathered) {
        status = Backend::success;
    } else {
        status = Backend::gather({input.data(), Config::hidden, plan.assignment_rows.data(), assignments,
                                  Config::hidden, workspace.bf16.data(), Config::hidden, plan.failure,
                                  release_tall_pdl<Backend>()}, stream);
    }
    if (status != Backend::success) return status;
#if defined(__CUDACC__) || defined(__HIPCC__)
    if (workspace.calibration)
        workspace.calibration->record_device(false, Config::hidden, Config::experts, assignments, offsets,
            in_place ? plan.assignment_rows.data() : nullptr, workspace.bf16.data(),
            in_place ? plan.rows : assignments, plan.failure, stream);
    const auto capture_down = [&](const std::uint16_t* image) {
        if (workspace.calibration)
            workspace.calibration->record_device(true, Config::intermediate, Config::experts, assignments, offsets,
                nullptr, image, assignments, plan.failure, stream);
    };
#endif
    bool epilogue = false;
    if constexpr (activation_epilogue<Config, Backend>)
        epilogue = plan.form == grouped_microscaled::Form::bf16_tile && workspace.activation.size() >= need.activation &&
                   reinterpret_cast<std::uintptr_t>(workspace.activation.data()) % 16U == 0U;
    if (epilogue) {
        // The plan's down inputs address BF16 activation rows in workspace.bf16: rebased into workspace.activation
        // (gate-up stores there, down reads there), so gate-up never writes over gathered rows still being read.
        auto activated = gate_up;
        activated.pair_rows = plan.down.data();
        activated.rebase_from = workspace.bf16.data();
        activated.rebase_to = workspace.activation.data();
        activated.gate_cap = Config::Activation::gate_cap;
        activated.up_cap = Config::Activation::up_cap;
        if constexpr (requires { Config::Activation::form; })
            activated.activation = Config::Activation::form;
        auto rebased = down;
        rebased.rebase_from = workspace.bf16.data();
        rebased.rebase_to = workspace.activation.data();
        if constexpr (in_place) status = project_activated<Config, Backend>(plan.physical_layer, rows_in_place(activated), stream);
        else status = project_activated<Config, Backend>(plan.physical_layer, activated, stream);
        if (status != Backend::success) return status;
#if defined(__CUDACC__) || defined(__HIPCC__)
        capture_down(workspace.activation.data());
#endif
#if defined(__HIPCC__)
        if constexpr (down_image<Config, Backend>) {
            if (down_arrivals) {
                using enum weight::microscaled::MatrixFormat;
                grouped_microscaled::DownCombineArgs fused{rebased,
                    {workspace.fp32.data(), Config::hidden, plan.combine_rows.data(), plan.assignment_weights.data(),
                     plan.rows, Config::top_k, Config::hidden, output.data(), Config::hidden, plan.failure},
                    down_arrivals};
                return Config::format(plan.physical_layer) == nvfp4
                    ? grouped_microscaled::launch_down_combine<nvfp4>(fused, stream)
                    : grouped_microscaled::launch_down_combine<mxfp8>(fused, stream);
            }
            // The gathered / token rows in workspace.bf16 are dead once gate-up has read them (stream order): down
            // stores the BF16 image of its sums there, at the index of each FP32 sum (down reads workspace.activation).
            // workspace.bf16 holds assignments x max(hidden, intermediate) elements (checked above): every down sum.
            if (workspace.nan_seen) {
                grouped_microscaled::DownImageArgs imaged{};
                static_cast<grouped_microscaled::Args&>(imaged) = rebased;
                imaged.image_from = workspace.fp32.data();
                imaged.image = workspace.bf16.data();
                imaged.nan_seen = workspace.nan_seen;
                const grouped_rows::CombineImageArgs combine{
                    workspace.bf16.data(), workspace.fp32.data(), workspace.nan_seen, Config::hidden,
                    plan.combine_rows.data(), plan.assignment_weights.data(), plan.rows, Config::top_k, Config::hidden,
                    output.data(), Config::hidden, plan.failure};
                // Combine (+ one-row tail) as the per-panel epilogue of the short down: same stores, two nodes fewer.
                if (image_arrivals) {
                    using enum weight::microscaled::MatrixFormat;
                    grouped_microscaled::DownImageCombineArgs fused{};
                    static_cast<grouped_microscaled::DownImageArgs&>(fused) = imaged;
                    fused.combine = combine;
                    fused.arrivals = image_arrivals;
                    if (workspace.down_tail && plan.rows == 1U) {
                        fused.tail = *workspace.down_tail;
                        fused.has_tail = true;
                    }
                    if (!grouped_microscaled::admits_image_combine(fused) && fused.has_tail) fused.has_tail = false;
                    if (grouped_microscaled::admits_image_combine(fused)) {
                        const auto fmt = Config::format(plan.physical_layer);
                        if (fmt == sp3) {
                            if constexpr (has_sp3<Config, Backend>)
                                status = grouped_microscaled::launch_image_combine<sp3>(fused, stream);
                            else
                                status = Backend::invalid_value;
                        } else {
                            status = fmt == nvfp4 ? grouped_microscaled::launch_image_combine<nvfp4>(fused, stream)
                                                  : grouped_microscaled::launch_image_combine<mxfp8>(fused, stream);
                        }
                        if (status == Backend::success && fused.has_tail && workspace.down_tail_done)
                            *workspace.down_tail_done = true;
                        return status;
                    }
                }
                status = project_image<Config, Backend>(plan.physical_layer, imaged, stream);
                if (status != Backend::success) return status;
                if (grouped_microscaled::folds_router_weight(gate_up.arithmetic))
                    return grouped_rows::combine_down_image<false>(combine, stream);
                return Backend::combine_image(combine, stream);
            }
        }
#endif
        status = project<Config, Backend>(plan.physical_layer, rebased, stream);
        if (status != Backend::success) return status;
    } else {
        if constexpr (in_place) {
            status = project<Config, Backend>(plan.physical_layer, rows_in_place(gate_up), stream);
        } else if (gathered) {
            if constexpr (requires {
                              Backend::template launch_gathered_gate_up<weight::microscaled::MatrixFormat::nvfp4>; }) {
                using weight::microscaled::MatrixFormat;
                // No PDL attribute, as the gather it replaces when no tall successor asked for an early release.
                status = Config::format(plan.physical_layer) == MatrixFormat::nvfp4
                    ? Backend::template launch_gathered_gate_up<MatrixFormat::nvfp4>(gate_up, token_source, stream)
                    : Backend::template launch_gathered_gate_up<MatrixFormat::mxfp8>(gate_up, token_source, stream);
            } else {
                status = Backend::invalid_value;
            }
        } else {
            status = project_rows(gate_up);
        }
        if (status != Backend::success) return status;
        if constexpr (!in_place && requires {
                          Backend::template launch_activated_down<weight::microscaled::MatrixFormat::nvfp4>;
                          Config::Activation::form; Config::Activation::gate_cap; Config::Activation::up_cap; }) {
            using weight::microscaled::MatrixFormat;
            const auto format = Config::format(plan.physical_layer);
            auto* const down_rows = reinterpret_cast<float*>(workspace.bf16.data());
            // The activation launch's own operands: [gate | up] rows of gate_width in workspace.fp32, whose BF16
            // image the down descriptors address in workspace.bf16 (never stored here).
            // route_fold (FAST class): the plan's expert-major route weights enter the activation's store.
            const bool folded = workspace.route_fold && plan.assignment_weights.data() != nullptr;
            const grouped_microscaled::ActivatedDown source{workspace.fp32.data(), down_rows, Config::Activation::gate_cap,
                                                            Config::Activation::up_cap, workspace.bf16.data(), gate_width,
                                                            folded ? plan.assignment_weights.data() : nullptr};
            if (workspace.activation_prologue && !workspace.calibration && !native_mxfp8 &&
                (format == MatrixFormat::nvfp4 || format == MatrixFormat::mxfp8) &&
                Config::Activation::form == expert_activation::Form::softcapped_swiglu &&
                expert_activation::fits_form(Config::Activation::form, Config::Activation::gate_cap,
                                             Config::Activation::up_cap) &&
                reinterpret_cast<std::uintptr_t>(workspace.bf16.data()) % alignof(float) == 0U &&
                activation_prologue_fits<Config>(workspace, assignments) &&
                grouped_microscaled::activated_down_admits(down, source, Backend::activated_down_rows,
                                                           Backend::activated_down_outputs)) {
                // Invariants of this branch (review P3-1, P3-2):
                // - the down launch carries no PDL attribute and nothing here releases one (the separate chain's
                //   activation would): the prologue reads [gate | up] rows the gate-up launch must have completed;
                // - the down sums go into workspace.bf16, the gathered token image. Nothing later in this visit reads
                //   that image: gate-up (above, complete by stream order) was its only reader, the combine below is
                //   the only launch left and it reads the sums; a shared expert, a down-image combine or a down tail
                //   are other branches of this function and never follow this one;
                // - calibration is excluded (capture_down would read the BF16 activation image, which is not stored).
                status = format == MatrixFormat::nvfp4
                    ? Backend::template launch_activated_down<MatrixFormat::nvfp4>(down, source, stream)
                    : Backend::template launch_activated_down<MatrixFormat::mxfp8>(down, source, stream);
                if (status != Backend::success) return status;
                return launch_combine<Config>(
                    {down_rows, Config::hidden, plan.combine_rows.data(), plan.assignment_weights.data(), plan.rows,
                     Config::top_k, Config::hidden, output.data(), Config::hidden, plan.failure}, workspace, stream,
                    !folded);
            }
        }
        status = Config::Activation::launch({workspace.fp32.data(), workspace.bf16.data(), assignments,
                                            Config::intermediate, gate_width, Config::intermediate, plan.failure,
                                            expert_activation::Form::softcapped_swiglu, release_tall_pdl<Backend>()},
                                           stream);
        if (status != Backend::success) return status;
#if defined(__CUDACC__) || defined(__HIPCC__)
        capture_down(workspace.bf16.data());
#endif
        status = project_rows(down);
        if (status != Backend::success) return status;
    }
    const grouped_rows::CombineArgs combine{
        workspace.fp32.data(), Config::hidden, plan.combine_rows.data(), plan.assignment_weights.data(),
        plan.rows, Config::top_k, Config::hidden, output.data(), Config::hidden, plan.failure};
#if defined(__HIPCC__)
    if (grouped_microscaled::folds_router_weight(gate_up.arithmetic))
        return grouped_rows::combine_down<false>(combine, stream);
#endif
    return launch_combine<Config>(combine, workspace, stream);
}

}  // namespace detail

// Upload or build the plan on this stream before launching. Keep all buffers
// alive through completion and check the device failure word before consuming output.
template<class Config, class Backend>
inline typename Backend::Status enqueue(
    const DevicePlan& plan, std::span<const float> input, std::span<float> output,
    Workspace workspace, typename Backend::Stream stream) {
    if (workspace.arithmetic != grouped_microscaled::Arithmetic::bf16 ||
        plan.schedule == grouped_microscaled::Schedule::short_wmma ||
        grouped_microscaled::pretile_descriptor_rows(plan.schedule) != 0U) return Backend::invalid_value;
    detail::Visit visit{};
    if (!detail::preflight_visit<Config, Backend>(plan, input, output, workspace, visit)) return Backend::invalid_value;
    return detail::enqueue_visit<Config, Backend>(plan, input, output, workspace, visit, stream);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
template<class Caps>
struct SoftcappedSwigluBf16 {
    static constexpr auto form = expert_activation::Form::softcapped_swiglu;
    static constexpr float gate_cap = Caps::gate;
    static constexpr float up_cap = Caps::up;
    static constexpr auto launch = [](const expert_activation::Args& args, auto stream) {
        return expert_activation::launch(args, Caps::gate, Caps::up, stream);
    };
};

struct GeluTanhBf16 {
    static constexpr auto form = expert_activation::Form::gelu_tanh;
    static constexpr float gate_cap = 0.0F, up_cap = 0.0F;
    static constexpr auto launch = [](expert_activation::Args args, auto stream) {
        args.form = form;
        return expert_activation::launch(args, gate_cap, up_cap, stream);
    };
};

struct Bf16Combine {
    static constexpr auto launch = grouped_rows::combine;
};
#endif

// The route hook owns selection. Its outputs feed the common CSR planner and
// the same execution path used with an uploaded host plan.
// The matrices span addresses device memory. Resolve the activation operand
// against the host bank before uploading it (e.g. bind_block_scaled_decode).
template<class Config, class Backend, class Route, class ProjectionOverride = std::nullptr_t>
inline typename Backend::Status enqueue_resident(
    unsigned layer, unsigned rows, std::span<const float> input, std::span<const float> logits,
    std::span<const float> bias, std::span<float> output, RouteBuffers route,
    std::span<const ExpertWeights> device_matrices, device_grouped::CsrTables csr, device_grouped::Output out,
    Workspace workspace, typename Backend::Stream stream, LogitExtent logit_extent, Route select,
    grouped_microscaled::Decode decode = grouped_microscaled::Decode::reference,
    grouped_w4a4::Activations activations = grouped_w4a4::Activations::bf16,
    grouped_microscaled::Schedule schedule = grouped_microscaled::Schedule::automatic,
    grouped_iu4a4::Selection iu4 = {},
    grouped_microscaled::Form form = grouped_microscaled::Form::bf16_tile, bool native_mxfp8 = false,
    ProjectionOverride projection_override = nullptr, bool block_scaled_decode = false,
    std::span<const ExpertWeights> small_host_matrices = {}, bool narrow_decode_tiles = false,
    bool bf16_panel = false) {
    using Planner = typename Backend::template Planner<Config::experts, Config::top_k>;
    const auto status_at = [&](const char* stage, typename Backend::Status status) {
        return detail::block_scaled_status<Backend>(block_scaled_decode, layer, rows, activations, stage, status);
    };
    if constexpr (!std::is_same_v<ProjectionOverride, std::nullptr_t>)
        if ((schedule == grouped_microscaled::Schedule::register_decode ||
             schedule == grouped_microscaled::Schedule::histogram ||
             schedule == grouped_microscaled::Schedule::short_wmma ||
             grouped_microscaled::pretile_descriptor_rows(schedule) != 0U) && projection_override)
            return Backend::invalid_value;
    if (form == grouped_microscaled::Form::small_f16 && !admit_small<Config>(layer, small_host_matrices))
        return status_at("small projection bank admission", Backend::invalid_value);
    unsigned descriptor_rows = Backend::rows_per_tile;
    const unsigned pretile_rows = grouped_microscaled::pretile_descriptor_rows(schedule);
    const bool fp16 = grouped_microscaled::is_fp16(workspace.arithmetic);
    if (fp16 && schedule != grouped_microscaled::Schedule::short_wmma && pretile_rows == 0U)
        return Backend::invalid_value;
    if (fp16 || pretile_rows != 0U) {
        if constexpr (!requires { Backend::register_decode; }) return Backend::invalid_value;
        if (iu4.images || native_mxfp8 || block_scaled_decode || activations != grouped_w4a4::Activations::bf16 ||
            form != grouped_microscaled::Form::bf16_tile)
            return Backend::invalid_value;
    }
    if (pretile_rows != 0U) {
        descriptor_rows = pretile_rows;
        out.tile_capacity = std::min(out.tile_capacity,
            device_grouped::tile_bound(rows, Config::top_k, Config::experts, descriptor_rows));
    }
    // Plan tile of the BF16 tall body (grouped_plan_tile.hpp; backend opt-in, process switch, bits unchanged): panels of
    // 64 rows while the mean routed rows per expert fit them, on the plain automatic/tall BF16 tile route only.
    if constexpr (requires { Backend::tall_plan_tile; }) {
        bool overridden = false;
        if constexpr (!std::is_same_v<ProjectionOverride, std::nullptr_t>)
            overridden = static_cast<bool>(projection_override);
        if (!overridden && !block_scaled_decode && !native_mxfp8 && !iu4.images && !fp16 && pretile_rows == 0U &&
            form == grouped_microscaled::Form::bf16_tile && activations == grouped_w4a4::Activations::bf16 &&
            (schedule == grouped_microscaled::Schedule::automatic || schedule == grouped_microscaled::Schedule::tall)) {
            const unsigned panel = grouped_plan_tile::descriptor_rows(grouped_plan_tile::process_mode(), rows, Config::top_k,
                                                                      Config::experts, out.tile_capacity, descriptor_rows);
            grouped_plan_tile::bind_receipt(rows, Config::top_k, Config::experts, panel, descriptor_rows);
            descriptor_rows = panel;
        }
    }
    if (block_scaled_decode) {
        using Format = weight::microscaled::MatrixFormat;
        const bool mx = activations == grouped_w4a4::Activations::mxfp8;
        const bool supported = mx ? requires { Backend::quantize_mxfp8; Backend::launch_mxfp8_image; }
                                  : requires { &Backend::launch_w4a4; };
        if (!supported)
            return status_at("backend has no block-scaled projection body", Backend::invalid_value);
        if (layer >= Config::layers ||
            !(mx ? Config::format(layer) == Format::mxfp8 :
              grouped_w4a4::w4a4_gate_up(activations) && Config::format(layer) == Format::nvfp4))
            return status_at("block-scaled operand does not match the resident bank", Backend::invalid_value);
        if (!nvfp4_image_fits<Config>(workspace.nvfp4, rows, activations))
            return status_at("block-scaled activation workspace size or alignment", Backend::invalid_value);
        if (grouped_w4a4::adaptive_decode_rows_enabled())
            descriptor_rows = block_scaled_descriptor_rows(rows, Config::top_k, Config::experts,
                                                           out.tile_capacity, descriptor_rows);
        out.tile_capacity = std::min(out.tile_capacity,
            device_grouped::tile_bound(rows, Config::top_k, Config::experts, descriptor_rows));
    }
    // BF16 tile panel (engine-bound, default off): only the plain BF16 tile of the automatic schedule on a backend with the
    // trait; any other operand, image or schedule keeps the incumbent cut.
    if constexpr (requires { Backend::bf16_panel; }) {
        if (bf16_panel && Backend::bf16_panel && !block_scaled_decode && pretile_rows == 0U && !fp16 && !iu4.images &&
            !native_mxfp8 && activations == grouped_w4a4::Activations::bf16 &&
            form == grouped_microscaled::Form::bf16_tile && schedule == grouped_microscaled::Schedule::automatic) {
            descriptor_rows = bf16_panel_descriptor_rows(rows, Config::top_k, Config::experts, out.tile_capacity,
                                                         descriptor_rows);
            out.tile_capacity = std::min(out.tile_capacity,
                device_grouped::tile_bound(rows, Config::top_k, Config::experts, descriptor_rows));
        }
    }
    device_grouped::Args args{};
    if (!prepare_resident<Config, Backend>(layer, rows, route, device_matrices, csr, out, workspace, args, descriptor_rows)) {
        return status_at("CSR buffers, descriptor capacity or row geometry", Backend::invalid_value);
    }
    const auto logit_elements = std::size_t{rows} * Config::experts;
    if (logits.size() < logit_elements || (logit_extent == LogitExtent::exact && logits.size() != logit_elements) ||
        input.size() < std::size_t{rows} * Config::hidden || output.size() < std::size_t{rows} * Config::hidden ||
        bias.size() != Config::experts || route.scratch.size() < Planner::scratch_bytes(rows) / sizeof(unsigned)) {
        return status_at("router buffers or CSR scratch size", Backend::invalid_value);
    }
    const auto assignments = std::size_t{rows} * Config::top_k;
    const auto tiles = args.out.tile_capacity;
    DevicePlan plan{layer, rows, {args.csr.rows, assignments}, {args.out.combine_rows, assignments},
                          {args.out.assignment_weights, assignments}, {args.out.gate_up, tiles},
                          {args.out.down, tiles}, args.out.tile_count, args.out.failure, decode, activations, schedule, iu4, form};
    plan.native_mxfp8 = native_mxfp8;
    plan.block_scaled_decode = block_scaled_decode;
    plan.descriptor_rows = descriptor_rows;
#if defined(__CUDACC__) && !defined(__HIPCC__)
    const bool wide_decode_tiles = block_scaled_decode && activations == grouped_w4a4::Activations::nvfp4 &&
        grouped_w4a4::wide_decode_tiles(rows) && grouped_w4a4::wide_decode_tiles_enabled();
#else
    constexpr bool wide_decode_tiles = false;
#endif
    if ((narrow_decode_tiles || wide_decode_tiles) && block_scaled_decode &&
        activations == grouped_w4a4::Activations::nvfp4) {
        const auto tile_rows = std::min(rows, descriptor_rows);
        const auto mean = static_cast<unsigned>((assignments + Config::experts - 1U) / Config::experts);
        const auto gate = grouped_w4a4::narrow_decode_tile(tile_rows, true, mean);
        const auto down = grouped_w4a4::narrow_decode_tile(tile_rows, false, mean);
        if ((2U * Config::intermediate) % gate.outputs == 0U && Config::hidden % down.outputs == 0U) {
            plan.gate_up_tile = gate;
            plan.down_tile = down;
        }
    }
    detail::Visit visit{};
    if (!detail::preflight_visit<Config, Backend>(plan, input, output, workspace, visit))
        return status_at("projection geometry or workspace admission", Backend::invalid_value);

    [[maybe_unused]] bool sparse_plan = false;
#if defined(__CUDACC__) && !defined(__HIPCC__)
    args.out.publication = device_grouped::wide_publication(
        args.out.publication, rows, args.rows_per_tile, device_grouped::scatter_publication_enabled());
    if constexpr (requires { Backend::template materialize_sparse<Config::experts, Config::top_k>; })
        sparse_plan = workspace.sparse_plan && device_grouped::sparse_plan_admits(args);
#endif
#if defined(__HIPCC__)
    if constexpr (requires { Backend::register_decode; }) {
        constexpr unsigned k64 = grouped_microscaled::kRegisterDecodeStageK;
        const bool short_wmma = schedule == grouped_microscaled::Schedule::short_wmma;
        sparse_plan = grouped_microscaled::is_sparse_decode(schedule) &&
            !iu4.images && !native_mxfp8 && !block_scaled_decode &&
            activations == grouped_w4a4::Activations::bf16 && form == grouped_microscaled::Form::bf16_tile &&
            Config::hidden % k64 == 0U && Config::intermediate % k64 == 0U &&
            device_grouped::fits_sparse_decode(args) && grouped_microscaled::register_wmma::sparse_device();
        if (schedule == grouped_microscaled::Schedule::histogram &&
            Config::hidden % k64 == 0U && Config::intermediate % k64 == 0U &&
            rows >= grouped_microscaled::kMinRegisterRowsPerExpert) {
            args.register_crossover = grouped_microscaled::register_wmma::crossover();
            // No expert can own more than one assignment per token.
            if (args.register_crossover != 0U && rows >= args.register_crossover &&
                lowprec::hip_register_decode_capability(hip::arch::detail::current_device_caps().arch).register_wmma) {
                args.register_selected = route.scratch.data() + device_grouped::kRegisterVerdictWord;
                visit.gate_up.register_selected = visit.down.register_selected = args.register_selected;
            }
        }
        using enum weight::microscaled::MatrixFormat;
        const auto format = Config::format(layer);
        if (pretile_rows != 0U || fp16) {
            if constexpr (!activation_epilogue<Config, Backend>) return Backend::invalid_value;
            const auto& image = workspace.sparse_pretile;
            constexpr unsigned n128 = core::microscaled_pretile::kWideColumns;
            if (format != nvfp4 || !image.wide || !image.gate_up || !image.down ||
                workspace.activation.size() < visit.need.activation ||
                reinterpret_cast<std::uintptr_t>(workspace.activation.data()) % 16U != 0U ||
                core::microscaled_pretile::matrix_bytes(visit.gate_up.inputs, visit.gate_up.outputs, n128) == 0U ||
                core::microscaled_pretile::matrix_bytes(visit.down.inputs, visit.down.outputs, n128) == 0U ||
                !grouped_microscaled::register_wmma::sparse_device())
                return Backend::invalid_value;
            visit.gate_up.descriptor_experts = visit.down.descriptor_experts = csr.experts;
            visit.gate_up.nvfp4_pretile = image.gate_up;
            visit.down.nvfp4_pretile = image.down;
            if (fp16) visit.gate_up.arithmetic = visit.down.arithmetic = workspace.arithmetic;
            if (grouped_microscaled::folds_router_weight(workspace.arithmetic)) {
                visit.gate_up.activation_weights = plan.assignment_weights.data();
                visit.gate_up.activation_begins = csr.begins;
            }
        }
        if (args.register_selected || schedule == grouped_microscaled::Schedule::register_decode ||
            (sparse_plan && !short_wmma && format == nvfp4 &&
             grouped_microscaled::register_wmma::sparse_scale_cache())) {
            visit.gate_up.descriptor_experts = visit.down.descriptor_experts = csr.experts;
            visit.gate_up.nvfp4_scales = workspace.register_scales.gate_up;
            visit.down.nvfp4_scales = workspace.register_scales.down;
        }
        if (short_wmma && (!sparse_plan || (format != nvfp4 && format != mxfp8 && format != sp3) ||
            visit.gate_up.outputs % core::microscaled_pretile::kWideColumns != 0U ||
            visit.down.outputs % core::microscaled_pretile::kWideColumns != 0U))
            return Backend::invalid_value;
        if (sparse_plan && (format == nvfp4 || format == mxfp8 || (short_wmma && format == sp3))) {
            if constexpr (requires { Backend::token_rows; }) {
                static const bool csr_image = envcfg::flag("STRIX_HIP_MOE_SPARSE_CSR_IMAGE", false, EnvFlagMatch::exact);
                if (short_wmma || csr_image) {
                    args.sparse_token_input = input.data();
                    visit.token_image_ready = true;
                }
            }
            if constexpr (activation_epilogue<Config, Backend>) {
                const bool activated = workspace.activation.size() >= visit.need.activation &&
                    reinterpret_cast<std::uintptr_t>(workspace.activation.data()) % 16U == 0U;
                const auto& image = workspace.sparse_pretile;
                // The image operand format: NVFP4 banks read the NVFP4 image, SP3 banks their SP3 N128 image.
                const bool image_format = (format == nvfp4 || format == sp3) && image.format == format;
                if (short_wmma) {
                    if (!activated || ((format == nvfp4 || format == sp3) &&
                                       (!image.wide || !image.gate_up || !image.down || !image_format)))
                        return Backend::invalid_value;
                    visit.gate_up.pair_rows = plan.down.data();
                }
                if (activated && image_format && image.gate_up && image.down &&
                    image.wide == short_wmma) {
                    visit.gate_up.descriptor_experts = visit.down.descriptor_experts = csr.experts;
                    visit.gate_up.nvfp4_pretile = image.gate_up;
                    visit.down.nvfp4_pretile = image.down;
                }
                if constexpr (down_image<Config, Backend>) {
                    if (short_wmma) {
                        workspace.nan_seen = route.scratch.data();
                        args.sparse_nan_seen = workspace.nan_seen;
                        // Panel arrivals of the combine epilogue after the nan word and the verdict word.
                        const auto panels = Config::hidden / core::microscaled_pretile::kWideColumns;
                        constexpr std::size_t first = device_grouped::kRegisterVerdictWord + 1U;
                        if (activated && (format == nvfp4 || format == mxfp8 || format == sp3) &&
                            grouped_microscaled::image_combine_enabled() &&
                            Config::hidden % core::microscaled_pretile::kWideColumns == 0U &&
                            route.scratch.size() >= first + panels) {
                            args.sparse_panels = panels;
                            visit.image_arrivals = args.sparse_arrivals = route.scratch.data() + first;
                        }
                    } else {
                        const auto panels = Config::hidden / grouped_microscaled::sparse_output_panel();
                        if (activated && grouped_microscaled::sparse_down_combine() && route.scratch.size() >= panels) {
                            args.sparse_panels = panels;
                            visit.down_arrivals = args.sparse_arrivals = route.scratch.data();
                        }
                    }
                }
            } else if (short_wmma) {
                return Backend::invalid_value;
            }
        }
    }
#endif
    if (block_scaled_decode && block_scaled_trace_enabled()) {
        const bool adaptive = grouped_w4a4::adaptive_decode_rows_enabled();
        const auto gate = grouped_w4a4::select_decode_tile(plan.gate_up_tile, visit.gate_up.max_tile_rows, adaptive);
        const auto down = grouped_w4a4::select_decode_tile(plan.down_tile, visit.down.max_tile_rows, adaptive);
        std::fprintf(stderr, "strix-moe-block-scaled-plan layer=%u rows=%u assignments=%zu mean=%u "
                     "descriptor_rows=%u descriptor_bound=%u tile_rows=%u gate_n=%u gate_k=%u down_n=%u down_k=%u "
                     "operands=%s adaptive=%s dispatch=block-scaled max_tile_rows=%u "
                     "gate_form=M%uN%uS%u down_form=M%uN%uS%u\n",
                     layer, rows, assignments, visit.gate_up.mean_tile_rows, descriptor_rows, tiles, gate.rows,
                     visit.gate_up.outputs, visit.gate_up.inputs, visit.down.outputs, visit.down.inputs,
                     grouped_w4a4::identity(activations), adaptive ? "on" : "off", visit.gate_up.max_tile_rows,
                     gate.rows, gate.outputs, gate.stages ? gate.stages : grouped_w4a4::decode_tile_stages(gate.rows),
                     down.rows, down.outputs, down.stages ? down.stages : grouped_w4a4::decode_tile_stages(down.rows));
        if constexpr (requires { Backend::native_mxfp8_supported; }) {
            std::fprintf(stderr, "strix-moe-csr-publication/v1 layer=%u rows=%u mode=%s\n", layer, rows,
                         sparse_plan ? "sparse" : args.out.publication == device_grouped::Publication::scatter
                                          ? "scatter" : "separate");
        }
    }
    serve::step_family(serve::StepFamily::moe_route, stream);  // STRIX_STEP_FAMILY_TIMER (a static load when off)
    // A route hook that can run the sparse plan as its own epilogue (select.sparse_plan, HIP) replaces the
    // selection + materialize_sparse pair by one launch with the same stores; otherwise the two stages below.
    std::optional<typename Backend::Status> routed_plan;
#if defined(__HIPCC__)
    if constexpr (requires { select.sparse_plan(args, stream); }) {
        if (sparse_plan) routed_plan = select.sparse_plan(args, stream);
    }
#endif
    if (routed_plan) {
        if (*routed_plan != Backend::success) return status_at("expert routing + CSR materialization", *routed_plan);
    } else {
        auto status = select(logits, bias, route, rows, stream);
        if (status != Backend::success) return status_at("expert routing", status);
        serve::step_family(serve::StepFamily::moe_plan, stream);
        status = [&] {
#if defined(__HIPCC__) || defined(__CUDACC__)
            if constexpr (requires { Backend::template materialize_sparse<Config::experts, Config::top_k>; }) {
                if (sparse_plan)
                    return Backend::template materialize_sparse<Config::experts, Config::top_k>(args, stream);
            }
#endif
            return Backend::template materialize<Config::experts, Config::top_k>(args, route.scratch, stream);
        }();
        if (status != Backend::success) return status_at("CSR materialization", status);
    }
    serve::step_family(serve::StepFamily::moe_experts, stream);
    if constexpr (!std::is_same_v<ProjectionOverride, std::nullptr_t>)
        if (projection_override) {
            if (workspace.calibration) return Backend::invalid_value;
            return status_at("projection override", projection_override(plan, visit, input, output, workspace, csr, stream));
        }
    // Small-M plan-driven bodies, chosen per launch by the shared expert GEMM table (expert_gemm_select.hpp) for the layer's
    // format, the device and the row count; one-term W4A4 / MXFP8 operand classes only.
    if constexpr (requires { Backend::small_m_gate; Backend::small_m_down; typename Backend::SmallMArgs; }) {
        const auto body = block_scaled_decode && !workspace.calibration &&
            (activations == grouped_w4a4::Activations::nvfp4 || activations == grouped_w4a4::Activations::mxfp8)
            ? expert_small_m::selected(workspace.small_m, Config::format(layer), layer, rows)
            : expert_gemm::Body::incumbent;
        if (body != expert_gemm::Body::incumbent) {
            if (block_scaled_trace_enabled()) {
                const auto l = expert_small_m::layout(rows, Config::top_k, Config::experts, Config::hidden, Config::intermediate);
                std::fprintf(stderr, "strix-moe-small-m/v1 layer=%u rows=%u body=%s tile_rows=%u max_ctas=%u padded=%u\n",
                             layer, rows,
                             expert_gemm::name(body).data(),
                             l.plan.tile, l.plan.max_ctas, l.plan.rows);
            }
            return status_at("small-M expert GEMM",
                             detail::enqueue_small_m<Config, Backend>(plan, input, output, workspace,
                                                                      {route.ids.data(), std::size_t{rows} * Config::top_k},
                                                                      device_matrices, body, stream));
        }
    }
    return detail::enqueue_visit<Config, Backend>(plan, input, output, workspace, visit, stream, csr.offsets);
}

}  // namespace strix::moe_core::grouped_dispatch
