#include "strix/exec/catalog.hpp"

#include "strix/device/runtime.hpp"
#include "strix/execution_binding.hpp"
#include "strix/hip/arch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace strix::device {

ArchMask arch_mask(std::string_view arch) noexcept {
    if (arch == "sm_120" || arch == "sm_120a") return ArchMask::sm120;
    if (arch == "sm_121" || arch == "sm_121a") return ArchMask::sm121;
    if (arch == "sm_89") return ArchMask::sm89;
    if (arch == "sm_100" || arch == "sm_100a") return ArchMask::sm100;
    if (arch == "sm_103" || arch == "sm_103a") return ArchMask::sm103;
    if (arch == "sm_130" || arch == "sm_130a") return ArchMask::sm130;
    arch = hip::arch::base_name(arch);
    if (arch == "gfx1150") return ArchMask::gfx1150;
    if (arch == "gfx1151") return ArchMask::gfx1151;
    if (arch == "gfx1152") return ArchMask::gfx1152;
    if (arch == "gfx1153") return ArchMask::gfx1153;
    if (arch == "gfx1200") return ArchMask::gfx1200;
    if (arch == "gfx1201") return ArchMask::gfx1201;
    if (arch == "gfx942") return ArchMask::gfx942;
    if (arch == "gfx950") return ArchMask::gfx950;
    return ArchMask::none;
}

} // namespace strix::device

namespace strix::exec {
namespace {

auto key_fields(const KernelKey& key) noexcept {
    return std::tie(key.op, key.form, key.weight.name, key.weight.revision, key.act, key.rows,
                    key.dim_class, key.prologue, key.epilogue, key.math);
}

template <OperandClass Act>
double peak_tops(const device::Peaks& peaks) {
    return operand_peak_tops(Act, peaks, /*dp4a_from_fp32=*/false);
}

// An optimistic roofline estimate, in microseconds. Missing required profile
// facts yield infinity. Launch overhead and utilization need calibration.
double roof_time(double work, double rate, double units) noexcept {
    if (work == 0) return 0;
    return rate > 0 && std::isfinite(rate) ? work / rate / units : std::numeric_limits<double>::infinity();
}

double sanitize_efficiency(double value) noexcept {
    return (std::isfinite(value) && value > 0.0) ? std::min(value, 1.0) : 1.0;
}

double sanitize_overhead_us(double value) noexcept {
    return (std::isfinite(value) && value > 0.0) ? value : 0.0;
}

template <OperandClass Act>
EntryCost estimate(const LaunchSite& site, const device::Profile& profile) {
    const auto bytes = static_cast<double>(site.weight_bytes) + static_cast<double>(site.state_bytes);
    const double memory = roof_time(bytes, profile.memory_gbytes_ps, 1e3);
    const double compute = roof_time(2.0 * static_cast<double>(site.macs), peak_tops<Act>(profile.peaks), 1e6);
    return {std::max(memory, compute), site.weight_bytes, site.state_bytes, site.macs, site.launches, site.bytes_written};
}

void workspace(const LaunchSite& site, WorkspaceNeed& need) { need = site.scratch; }

EntryCost unpriced_single_launch(const LaunchSite& site, const device::Profile&) {
    return {std::numeric_limits<double>::infinity(), site.weight_bytes, site.state_bytes, site.macs, 1U, site.bytes_written};
}

void no_workspace(const LaunchSite&, WorkspaceNeed& need) { need = {}; }

RowsClass rows_class(std::uint32_t rows) {
    if (rows == 1) return RowsClass::r1;
    if (rows <= 8) return RowsClass::r2_8;
    if (rows <= 32) return RowsClass::r9_32;
    return RowsClass::tall;
}

template <RowsClass Rows, const LauncherRef& Launcher>
EntryLaunch bind_existing(const LaunchSite& site, EntryBinder& arena) {
    if (!arena.resolve || site.rows == 0 || site.rows > Launcher.max_rows || rows_class(site.rows) != Rows) return {};
    return arena.resolve(arena.context, Launcher, site);
}

template <OperandClass Act, RowsClass Rows, const LauncherRef& Launcher,
          auto Cost = estimate<Act>, auto Workspace = workspace>
constexpr KernelEntry instance(graph::Op op, FormId form, weight::FormatId format, device::ArchMask arch,
                               std::string_view identity, bool capturable) {
    return {.key = {op, form, format, Act, Rows}, .arch = arch, .identity = identity,
            .exact = lever::Exactness::bitwise, .cost = Cost, .workspace = Workspace,
            .bind = bind_existing<Rows, Launcher>,
            .launcher = &Launcher, .capturable = capturable};
}

// Each range refers to one declared launcher's weight and row keys in the v1
// inventory. Its variants share binding, arithmetic, cost and workspace callbacks.
struct TargetRange {
    std::size_t begin, end;
    device::ArchMask arch;
    std::string_view identity;
};

template <std::size_t N>
consteval auto expand_targets(std::span<const KernelEntry> entries, std::span<const TargetRange> targets) {
    std::array<KernelEntry, N> result{};
    std::size_t next = 0;
    for (const auto& target : targets) {
        for (auto i = target.begin; i < target.end; ++i) {
            auto& row = result.at(next++);
            row = entries[i];
            row.arch = target.arch;
            row.identity = target.identity;
        }
    }
    return result;
}

// BEGIN D4 INSTANCES
constexpr LauncherRef cuda_dense_rows{"strix::cuda_core::dense_rows",
    "src/cuda/core/dense/dense.cu", "fp32", 32U};
constexpr LauncherRef cuda_dense_rows_multi{"strix::cuda_core::dense_rows_multi",
    "src/cuda/core/dense/dense.cu", "fp32", 32U};
constexpr LauncherRef cuda_dense_mma{"strix::cuda_core::dense_mma_launch",
    "src/cuda/core/dense/dense_mma.cu", "mma3", 32U};
constexpr LauncherRef cuda_nvfp4_rows{"strix::cuda_core::nvfp4_dense_rows",
    "src/cuda/core/dense/nvfp4.cu", "w4a16.split_exact", 32U, cuda::arch::Feature::native_nvfp4};
constexpr LauncherRef cuda_nvfp4_rows_multi{"strix::cuda_core::nvfp4_dense_rows_multi",
    "src/cuda/core/dense/nvfp4.cu", "w4a16.split_exact", 32U, cuda::arch::Feature::native_nvfp4};
constexpr LauncherRef hip_dense_linear{"strix::core::dense_linear::enqueue_bf16_tight_rows",
    "src/core/dense_linear.hpp", "tight.fp32_store", 16U};
constexpr LauncherRef hip_fma_rows{"strix::core::fma_rows::launch_auto",
    "src/core/fma_rows.hpp", "pipe128.fp32_store", 32U};
constexpr LauncherRef hip_q8_gemv{"strix::q8_rows::launch",
    "src/hip_q8_rows_gemv.hpp", "linear_f32", 1U};
constexpr LauncherRef cuda_rms{"strix::cuda_core::rmsnorm",
    "src/cuda/core/norms/norms.cu", "fp32_gain", 65535U};
constexpr LauncherRef cuda_rms_bf16{"strix::cuda_core::rmsnorm_bf16",
    "src/cuda/core/norms/norms.cu", "bf16_gain.bf16_store", 65535U};
constexpr LauncherRef cuda_l2{"strix::cuda_core::l2norm",
    "src/cuda/core/norms/norms.cu", "fp32", 65535U};
constexpr LauncherRef cuda_gated_rms_swish{"strix::cuda_core::gated_rmsnorm",
    "src/cuda/core/norms/norms.cu", "swish", 65535U};
constexpr LauncherRef cuda_gated_rms_sigmoid{"strix::cuda_core::gated_rmsnorm",
    "src/cuda/core/norms/norms.cu", "sigmoid", 65535U};
constexpr LauncherRef hip_rms_bf16{"strix::ops::norm::enqueue_rms_bf16_rows",
    "src/ops/norm/rms_bf16_rows.hpp", "parallel", 2147483647U};
constexpr LauncherRef cuda_add{"strix::cuda_core::add_inplace",
    "src/cuda/core/norms/norms.cu", "inplace", 4294967040U};
constexpr LauncherRef hip_add{"strix::core::pointwise::elements",
    "src/core/pointwise.hpp", "add", 4294967295U};
constexpr LauncherRef hip_swiglu{"strix::ops::glu::launch_swiglu",
    "src/ops/glu/glu_device.hpp", "fp32", 4294967295U};
constexpr LauncherRef cuda_mix_bank_readout{"strix::cuda::mix::enqueue",
    "src/cuda/core/mix_cuda.cuh", "bank_softmax.f32.native", 4294967295U};
constexpr LauncherRef cuda_mix_bank_readout_tiled{"strix::cuda::mix::enqueue_tiled",
    "src/cuda/core/mix_cuda_latency.cuh", "bank_softmax.f32.native.tiled", 1U};
constexpr LauncherRef cuda_select_pick_ordered{"strix::cuda::core::select::enqueue_pick",
    "src/cuda/core/select_cuda.cuh", "ordered", 2147483647U};
constexpr LauncherRef cuda_select_pick_float{"strix::cuda::core::select::enqueue_pick",
    "src/cuda/core/select_cuda.cuh", "canonical_float", 2147483647U};
constexpr LauncherRef cuda_select_pick_raw{"strix::cuda::core::select::enqueue_pick",
    "src/cuda/core/select_cuda.cuh", "raw_float", 2147483647U};
constexpr LauncherRef cuda_select_pick_mask{"strix::cuda::core::select::enqueue_pick",
    "src/cuda/core/select_cuda.cuh", "eligible_float", 2147483647U};
constexpr LauncherRef cuda_select_score_relu_tree{"strix::cuda::core::select::enqueue_scores",
    "src/cuda/core/select_score.cuh", "relu_tree", 65535U};
constexpr LauncherRef cuda_select_score_weighted_fma{"strix::cuda::core::select::enqueue_scores",
    "src/cuda/core/select_score.cuh", "weighted_fma", 65535U};
constexpr LauncherRef cuda_select_score_weighted_bf16{"strix::cuda::core::select::enqueue_scores",
    "src/cuda/core/select_score.cuh", "weighted_bf16", 65535U};
constexpr LauncherRef cuda_select_score_weighted_bf16x3{"strix::cuda::core::select::enqueue_scores",
    "src/cuda/core/select_score.cuh", "weighted_bf16x3", 65535U};
constexpr LauncherRef cuda_select_score_weighted_fp4{"strix::cuda::core::select::enqueue_scores",
    "src/cuda/core/select_score.cuh", "weighted_fp4", 65535U};
constexpr LauncherRef cuda_select_score_block_max{"strix::cuda::core::select::enqueue_scores",
    "src/cuda/core/select_score.cuh", "block_max", 65535U};
constexpr LauncherRef cuda_select_score_block_max_tiled{"strix::cuda::core::select::enqueue_scores",
    "src/cuda/core/select_score.cuh", "block_max_tiled", 65535U};
constexpr LauncherRef cuda_select_score_weighted_fp8{"strix::cuda::core::select::enqueue_scores",
    "src/cuda/core/select_score.cuh", "weighted_fp8", 65535U};
constexpr LauncherRef cuda_decode_bf16_output_split{"strix::cuda_core::dense_bf16_mma3_r1_output_split",
    "src/cuda/core/dense/dense_mma.cu", "mma3_round.output_split", 1U};
constexpr LauncherRef cuda_decode_controller_norms_down{"strix::cuda_core::controller_block_down",
    "src/cuda/core/dense/dense_mma.cu", "controller.norms_down", 1U};
constexpr LauncherRef cuda_decode_controller_gate_norm{"strix::cuda_core::controller_block_gate",
    "src/cuda/core/dense/dense_mma.cu", "controller.gate_norm", 1U};
constexpr LauncherRef cuda_decode_controller_site_norms_down{"strix::cuda_core::controller_block_down",
    "src/cuda/core/dense/dense_mma.cu", "controller.site.norms_down", 1U};
constexpr LauncherRef cuda_decode_controller_site_gate_norm{"strix::cuda_core::controller_block_gate",
    "src/cuda/core/dense/dense_mma.cu", "controller.site.gate_norm", 1U};
constexpr LauncherRef cuda_decode_embedding{"strix::cuda_core::embedding_rows",
    "src/cuda/core/dense/dense.cu", "bf16", 1U};
constexpr LauncherRef cuda_decode_rms{"strix::cuda_core::rmsnorm_bf16",
    "src/cuda/core/norms/norms.cu", "r1", 1U};
constexpr LauncherRef cuda_decode_kv_convolution{"strix::cuda_core::enqueue_prepared_kv_convolution",
    "src/cuda/core/prepared_kv_write.cuh", "r1", 1U};
constexpr LauncherRef cuda_decode_append_kv{"strix::cuda_core::kv_store_prepared_bf16",
    "src/cuda/core/attn_production.cu", "step", 1U};
constexpr LauncherRef cuda_decode_prepared_flash{"strix::cuda_core::attention_prefill_prepared_bf16",
    "src/cuda/core/attn_flash.cu", "step.pad2", 1U};
constexpr LauncherRef cuda_decode_prepared_flash_split{"strix::cuda_core::attention_decode_prepared_split_bf16",
    "src/cuda/core/attn_flash_decode_split.cu", "step.split", 1U};
constexpr LauncherRef cuda_decode_finite{"strix::attn_core::enqueue_validate_prepared_finite",
    "src/attn_core/prepared_gqa_attention.hpp", "r1", 1U};
constexpr LauncherRef cuda_decode_convolution{"strix::core::causal_conv::launch_with_store",
    "src/core/short_convolution.hpp", "r1", 1U};
constexpr LauncherRef cuda_decode_clip{"strix::ops::norm::l2_clip_bf16",
    "src/ops/norm/norm_device.hpp", "r1", 1U};
constexpr LauncherRef cuda_decode_normalize{"strix::core::residual_mix::launch_normalize",
    "src/core/residual_mix.hpp", "r1", 1U};
constexpr LauncherRef cuda_decode_add{"strix::core::residual_mix::launch_add",
    "src/core/residual_mix.hpp", "r1", 1U};
constexpr LauncherRef cuda_decode_controller{"strix::core::residual_mix::launch_controller",
    "src/core/residual_mix.hpp", "r1", 1U};
constexpr LauncherRef cuda_decode_round_bf16{"strix::core::pointwise::elements",
    "src/core/pointwise.hpp", "bf16_round", 1U};
constexpr LauncherRef cuda_decode_sigmoid{"strix::core::pointwise::elements",
    "src/core/pointwise.hpp", "bf16_sigmoid_product", 1U};
constexpr LauncherRef cuda_decode_softcap{"strix::core::pointwise::elements",
    "src/core/pointwise.hpp", "bf16_softcap", 1U};
constexpr LauncherRef cuda_decode_relative{"strix::core::pointwise::elements",
    "src/core/row_transforms.hpp", "relative_bf16_d16", 1U};
constexpr LauncherRef cuda_decode_dense_fp32{"strix::cuda_core::dense_rows_multi",
    "src/cuda/core/dense/dense.cu", "fp32", 1U};
constexpr LauncherRef cuda_decode_dense_mma3{"strix::cuda_core::dense_rows_multi",
    "src/cuda/core/dense/dense.cu", "mma3", 1U};
constexpr LauncherRef cuda_decode_independent{"strix::cuda_core::dense_bf16_mma3_r1",
    "src/cuda/core/dense/dense_mma.cu", "mma3_independent", 1U};
constexpr LauncherRef cuda_decode_dense_round{"strix::cuda_core::dense_bf16_mma3_rows_round",
    "src/cuda/core/dense/dense_mma.cu", "mma3_round", 1U};
constexpr LauncherRef cuda_decode_pair_norm{"strix::core::residual_mix::launch_normalize_pair",
    "src/core/residual_mix.hpp", "r1", 1U};
constexpr LauncherRef cuda_decode_bank_batch{"strix::cuda::mix::enqueue_batch",
    "src/cuda/core/mix_cuda_latency.cuh", "bank_softmax.f32.native.tiled.batch", 1U};
constexpr LauncherRef cuda_decode_transition{"strix::cuda::mix::enqueue_transition",
    "src/cuda/core/mix_cuda_transition.cuh", "add.bank_softmax.rms_bf16.a8g32.row_owner", 1U};
constexpr LauncherRef cuda_decode_gate_up_nvfp4{"strix::moe_core::microscaled_r1::launch_gate_up",
    "src/moe_core/microscaled_r1.hpp", "r1.k8", 1U, cuda::arch::Feature::pdl};
constexpr LauncherRef cuda_decode_gate_up_mxfp8{"strix::moe_core::microscaled_r1::launch_gate_up",
    "src/moe_core/microscaled_r1.hpp", "r1.k8", 1U, cuda::arch::Feature::pdl};
constexpr LauncherRef cuda_decode_down_combine_nvfp4{"strix::moe_core::microscaled_r1::launch_down_combine",
    "src/moe_core/microscaled_r1.hpp", "r1.k8", 1U, cuda::arch::Feature::pdl};
constexpr LauncherRef cuda_decode_down_combine_mxfp8{"strix::moe_core::microscaled_r1::launch_down_combine",
    "src/moe_core/microscaled_r1.hpp", "r1.k8", 1U, cuda::arch::Feature::pdl};
constexpr LauncherRef cuda_decode_pick_part{"strix::cuda::core::head_argmax::pick_partial",
    "src/cuda/core/head_argmax.cuh", "plain", 1U};
constexpr LauncherRef cuda_decode_pick_final{"strix::cuda::core::head_argmax::pick_final",
    "src/cuda/core/head_argmax.cuh", "plain.index_or_none", 1U};
constexpr LauncherRef cuda_decode_dense_fp32_round{"strix::cuda_core::dense_bf16_fp32_r1_epilogue",
    "src/cuda/core/dense/dense.cu", "fp32_round", 1U};
constexpr LauncherRef cuda_decode_dense_fp32_softcap{"strix::cuda_core::dense_bf16_fp32_r1_epilogue",
    "src/cuda/core/dense/dense.cu", "fp32_softcap", 1U};
constexpr LauncherRef cuda_decode_convolution_round{"strix::core::causal_conv::launch_with_store",
    "src/core/short_convolution.hpp", "r1.round_bf16", 1U};
constexpr LauncherRef cuda_decode_embedding_q8{"strix::cuda_core::embedding_rows",
    "src/cuda/core/dense/dense.cu", "q8_0", 1U};
constexpr LauncherRef cuda_decode_gate_up_mma3{"strix::cuda_core::dense_gate_up_silu_rows",
    "src/cuda/core/dense/dense.cu", "mma3", 1U};
constexpr LauncherRef cuda_decode_rope{"strix::cuda_core::rope_apply",
    "src/cuda/core/norms/rope.cu", "device_position", 1U};
constexpr LauncherRef cuda_decode_kv_store{"strix::cuda_core::kv_store",
    "src/cuda/core/attn_production.cu", "linear", 1U};
constexpr LauncherRef cuda_decode_pick_part_pdl{"strix::cuda::core::head_argmax::pick_partial",
    "src/cuda/core/head_argmax.cuh", "pdl", 1U, cuda::arch::Feature::pdl};
constexpr LauncherRef cuda_decode_pick_final_pdl_index{"strix::cuda::core::head_argmax::pick_final",
    "src/cuda/core/head_argmax.cuh", "pdl.index", 1U, cuda::arch::Feature::pdl};
constexpr LauncherRef cuda_decode_gdn_convolution{"strix::cuda_core::gdn_row_span_convolution",
    "src/cuda/core/recur_parity.cu", "linear.parity", 1U};
constexpr LauncherRef cuda_decode_gdn_recurrence{"strix::cuda_core::gdn_row_span_recurrence",
    "src/cuda/core/recur_parity.cu", "linear.parity", 1U};
constexpr LauncherRef cuda_decode_attention_scores{"strix::cuda_core::attention_decode_row_phase",
    "src/cuda/core/attn_production.cu", "bf16.linear.scores", 1U};
constexpr LauncherRef cuda_decode_attention_values{"strix::cuda_core::attention_decode_row_phase",
    "src/cuda/core/attn_production.cu", "bf16.linear.values", 1U};
constexpr LauncherRef cuda_decode_attention_combine{"strix::cuda_core::attention_decode_row_phase",
    "src/cuda/core/attn_production.cu", "bf16.linear.combine", 1U};
constexpr LauncherRef cuda_moer_pipe_gate_up_nvfp4{"strix::moe_core::microscaled_r1::pipe::launch_gate_up",
    "src/cuda/core/moe_r1_pipe.cuh", "r1.k8.pipe", 1U};
constexpr LauncherRef cuda_moer_pipe_gate_up_mxfp8{"strix::moe_core::microscaled_r1::pipe::launch_gate_up",
    "src/cuda/core/moe_r1_pipe.cuh", "r1.k8.pipe", 1U};
constexpr LauncherRef cuda_moer_pipe_down_combine_nvfp4{"strix::moe_core::microscaled_r1::pipe::launch_down_combine",
    "src/cuda/core/moe_r1_pipe.cuh", "r1.k8.pipe", 1U};
constexpr LauncherRef cuda_moer_pipe_down_combine_mxfp8{"strix::moe_core::microscaled_r1::pipe::launch_down_combine",
    "src/cuda/core/moe_r1_pipe.cuh", "r1.k8.pipe", 1U};
constexpr LauncherRef cuda_decode_down_combine_tail_nvfp4{"strix::moe_core::microscaled_r1::launch_down_combine_tail",
    "src/moe_core/microscaled_r1.hpp", "r1.k8.conv4_residual", 1U, cuda::arch::Feature::pdl};
constexpr LauncherRef cuda_decode_down_combine_tail_mxfp8{"strix::moe_core::microscaled_r1::launch_down_combine_tail",
    "src/moe_core/microscaled_r1.hpp", "r1.k8.conv4_residual", 1U, cuda::arch::Feature::pdl};
constexpr LauncherRef hip_decode_embedding_bf16{"strix::core::enqueue_hip_bf16_embedding_rows",
    "src/core/hip_bf16_embedding_rows.hpp", "bf16", 1U};
constexpr LauncherRef hip_decode_rms_f32{"strix::ops::norm::rmsnorm_kernel",
    "src/ops/norm/norm_device.hpp", "fp32_gain.256", 1U};
constexpr LauncherRef hip_decode_rows_bf16{"strix::core::fma_rows::enqueue_bf16_rows",
    "src/core/fma_bf16_rows.hpp", "tight.fp32_store", 1U};
constexpr LauncherRef hip_decode_rows_heads_q8{"strix::q8_rows::launch_heads_f32",
    "src/hip_q8_rows_sites.hpp", "heads.f32", 1U};
constexpr LauncherRef hip_decode_head_q8{"strix::q8_rows::launch",
    "src/hip_q8_rows_gemv.hpp", "linear_f32", 1U};
constexpr LauncherRef hip_decode_head_bf16_softcap{"strix::core::enqueue_bf16_softcap_head",
    "src/core/bf16_lm_head.hpp", "bf16.softcap", 1U};
constexpr LauncherRef hip_decode_message_rms{"strix::core::residual_mix::launch_normalize",
    "src/core/residual_mix.hpp", "r1", 1U};
constexpr LauncherRef hip_decode_bank_mix{"strix::core::residual_mix::launch_mix",
    "src/core/residual_mix.hpp", "bank_softmax.r1", 1U};
constexpr LauncherRef hip_decode_bank_controller{"strix::core::residual_mix::launch_controller",
    "src/core/residual_mix.hpp", "r1", 1U};
constexpr LauncherRef hip_decode_mix_add{"strix::core::residual_mix::launch_add",
    "src/core/residual_mix.hpp", "r1", 1U};
constexpr LauncherRef hip_decode_mix_add_round{"strix::core::residual_mix::launch_add",
    "src/core/residual_mix.hpp", "r1.round_bf16", 1U};
constexpr LauncherRef hip_decode_convolution{"strix::core::causal_conv::launch_with_store",
    "src/core/short_convolution.hpp", "r1", 1U};
constexpr LauncherRef hip_decode_kv_append{"strix::attn_core::enqueue_prepared_gqa_glue",
    "src/attn_core/prepared_gqa_glue_hip.hpp", "conv4.clip.kv_append", 1U};
constexpr LauncherRef hip_decode_prepared_gqa{"strix::attn_core::enqueue_prepared_gqa_forward",
    "src/attn_core/prepared_gqa.hpp", "step", 1U};
constexpr LauncherRef hip_decode_route_wave{"strix::moe_core::enqueue_route_wave",
    "src/moe_core/route_wave_kernel.hpp", "r1", 1U};
constexpr LauncherRef hip_decode_gate_up_microscaled{"strix::moe_core::microscaled_r1::enqueue_gate_up",
    "src/moe_core/microscaled_r1.hpp", "r1.k8", 1U};
constexpr LauncherRef hip_decode_down_combine_microscaled{"strix::moe_core::microscaled_r1::enqueue_down_combine",
    "src/moe_core/microscaled_r1.hpp", "r1.k8", 1U};
constexpr LauncherRef hip_decode_gate_up_q4k_a8{"strix::moe_q4k_a8::enqueue_probe",
    "src/hip_moe_q4k_a8_probe.hip", "c1", 1U};
constexpr LauncherRef hip_decode_down_q4k_a8{"strix::moe_q4k_a8::enqueue_down_rawdots",
    "src/hip_moe_q4k_a8_probe.hip", "c1.quantize_rawdots", 1U};
constexpr LauncherRef hip_decode_moe_combine{"strix::moe_core::enqueue_combine",
    "src/moe_core/route_wave_kernel.hpp", "bf16_steps", 1U};
constexpr LauncherRef hip_decode_hc_mixes{"strix::core::hc::enqueue_mixes",
    "src/core/hc_core.hpp", "f32_fn", 1U};
constexpr LauncherRef hip_decode_hc_collapse{"strix::core::hc::enqueue_collapse",
    "src/core/hc_core.hpp", "f32", 1U};
constexpr LauncherRef hip_decode_hc_expand{"strix::core::hc::enqueue_expand",
    "src/core/hc_core.hpp", "f32", 1U};
constexpr LauncherRef hip_decode_rope{"strix::ops::rope::launch",
    "src/ops/rope/rope_device.hpp", "bf16_round", 1U};
constexpr LauncherRef hip_decode_group_select{"strix::attn_core::group_select::enqueue_select",
    "src/attn_core/group_select_kernel.hpp", "position_rows", 1U};
constexpr LauncherRef hip_decode_sparse_flash{"strix::attn_core::sparse::launch_flash_rows",
    "src/attn_core/sparse_flash_wmma.hpp", "mla.list", 1U};
constexpr LauncherRef hip_decode_window_flash{"strix::attn_core::sparse::launch_flash_rows",
    "src/attn_core/sparse_flash_wmma.hpp", "mla.window", 1U};
constexpr LauncherRef hip_decode_round_bf16{"strix::ops::glu::launch_epilogue",
    "src/ops/glu/glu_device.hpp", "round_bf16", 1U};
constexpr LauncherRef hip_decode_sigmoid_gate{"strix::ops::glu::launch_sigmoid_gate",
    "src/ops/glu/glu_device.hpp", "declared_exp.round_bf16", 1U};
constexpr LauncherRef hip_decode_swiglu{"strix::ops::glu::launch_swiglu",
    "src/ops/glu/glu_device.hpp", "declared_exp.round_bf16", 1U};
constexpr LauncherRef hip_decode_engram_prep{"strix::engram::hip::enqueue_row_prep",
    "src/engram/hip/row_kernel.hpp", "head_rms_bf16", 1U};
constexpr LauncherRef hip_decode_engram_inject{"strix::engram::hip::enqueue_inject",
    "src/engram/hip/inject_kernel.hpp", "normalized_bf16", 1U};
constexpr LauncherRef hip_decode_greedy{"strix::enqueue_hip_greedy_rows",
    "src/hip_generation_output.hip", "index", 1U};
constexpr LauncherRef hip_decode_embedding_copies{"strix::launch_hip_embedding_rows",
    "src/hip_embedding_launcher.hip", "fp32.copies", 1U};
constexpr LauncherRef hip_decode_dense_rows{"strix::launch_hip_dense_rows",
    "src/hip_lm_head_launcher.hip", "fp32_store", 1U};
constexpr LauncherRef hip_decode_head_dense_bf16{"strix::launch_hip_dense_rows",
    "src/hip_lm_head_launcher.hip", "fp32_store", 1U};
constexpr LauncherRef hip_decode_cache_store{"strix::attn_core::cache_rows::store_rows",
    "src/attn_core/cache_rows.hpp", "bf16", 1U};
constexpr LauncherRef hip_decode_group_pool_q8{"strix::attn_core::group_pool::pool_groups_kernel",
    "src/attn_core/group_pool.hpp", "q8_ape", 1U};
constexpr LauncherRef hip_decode_group_score{"strix::attn_core::group_scan::score_kernel",
    "src/attn_core/group_score_scan.hpp", "position_rows", 1U};
constexpr LauncherRef cuda_tall_bf16{"strix::cuda_core::dense_big_gemm",
    "src/cuda/core/dense/dense_big.cu", "bf16.terms3", 4294967295U};
constexpr LauncherRef cuda_tall_q8_bf16{"strix::cuda_core::dense_big_gemm",
    "src/cuda/core/dense/dense_big.cu", "q8.bf16.terms3.group-fold", 4294967295U};
constexpr LauncherRef cuda_tall_nvfp4_f16{"strix::cuda_core::dense_big_gemm",
    "src/cuda/core/dense/dense_big.cu", "nvfp4.f16.split-k", 4294967295U, cuda::arch::Feature::native_nvfp4};
constexpr LauncherRef cuda_tall_nvfp4_fp8{"strix::cuda_core::dense_big_gemm",
    "src/cuda/core/dense/dense_big.cu", "nvfp4.e4m3.row-scale", 4294967295U, cuda::arch::Feature::native_nvfp4};
constexpr LauncherRef cuda_tall_nvfp4_fp4{"strix::cuda::core::nvfp4::tile::gemm_enqueue",
    "src/cuda/core/nvfp4_tile.cu", "nvfp4.e2m1.row-tensor-scale", 4294967295U, cuda::arch::Feature::native_nvfp4};

constexpr KernelEntry cuda_entries[] = {
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_dense_rows>(
        graph::Op::linear, "rows", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_dense_rows>(
        graph::Op::linear, "rows", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_dense_rows>(
        graph::Op::linear, "rows", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_dense_rows>(
        graph::Op::linear, "rows", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_dense_rows>(
        graph::Op::linear, "rows", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_dense_rows>(
        graph::Op::linear, "rows", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_dense_rows>(
        graph::Op::linear, "rows", {"gguf.q8_0", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_dense_rows>(
        graph::Op::linear, "rows", {"gguf.q8_0", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_dense_rows>(
        graph::Op::linear, "rows", {"gguf.q8_0", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_dense_rows_multi>(
        graph::Op::linear, "rows.multi", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-multi-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_dense_rows_multi>(
        graph::Op::linear, "rows.multi", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-multi-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_dense_rows_multi>(
        graph::Op::linear, "rows.multi", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-multi-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_dense_rows_multi>(
        graph::Op::linear, "rows.multi", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-multi-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_dense_rows_multi>(
        graph::Op::linear, "rows.multi", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-multi-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_dense_rows_multi>(
        graph::Op::linear, "rows.multi", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-multi-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_dense_rows_multi>(
        graph::Op::linear, "rows.multi", {"gguf.q8_0", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-multi-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_dense_rows_multi>(
        graph::Op::linear, "rows.multi", {"gguf.q8_0", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-multi-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_dense_rows_multi>(
        graph::Op::linear, "rows.multi", {"gguf.q8_0", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-multi-fp32-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r1, cuda_dense_mma>(
        graph::Op::linear, "rows.multi", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-mma3-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r2_8, cuda_dense_mma>(
        graph::Op::linear, "rows.multi", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-mma3-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r9_32, cuda_dense_mma>(
        graph::Op::linear, "rows.multi", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-mma3-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r1, cuda_dense_mma>(
        graph::Op::linear, "rows.multi", {"gguf.q8_0", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-mma3-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r2_8, cuda_dense_mma>(
        graph::Op::linear, "rows.multi", {"gguf.q8_0", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-mma3-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r9_32, cuda_dense_mma>(
        graph::Op::linear, "rows.multi", {"gguf.q8_0", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-rows-mma3-v1", true),
    instance<OperandClass::f16_mma, RowsClass::r1, cuda_nvfp4_rows>(
        graph::Op::linear, "rows", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-nvfp4-rows-w4a16-v1", false),
    instance<OperandClass::f16_mma, RowsClass::r2_8, cuda_nvfp4_rows>(
        graph::Op::linear, "rows", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-nvfp4-rows-w4a16-v1", false),
    instance<OperandClass::f16_mma, RowsClass::r9_32, cuda_nvfp4_rows>(
        graph::Op::linear, "rows", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-nvfp4-rows-w4a16-v1", false),
    instance<OperandClass::f16_mma, RowsClass::r1, cuda_nvfp4_rows_multi>(
        graph::Op::linear, "rows.multi", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-nvfp4-rows-multi-w4a16-v1", false),
    instance<OperandClass::f16_mma, RowsClass::r2_8, cuda_nvfp4_rows_multi>(
        graph::Op::linear, "rows.multi", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-nvfp4-rows-multi-w4a16-v1", false),
    instance<OperandClass::f16_mma, RowsClass::r9_32, cuda_nvfp4_rows_multi>(
        graph::Op::linear, "rows.multi", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-nvfp4-rows-multi-w4a16-v1", false),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_rms>(
        graph::Op::norm, "norm.rms", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-norm-rms-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_rms>(
        graph::Op::norm, "norm.rms", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-norm-rms-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_rms>(
        graph::Op::norm, "norm.rms", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-norm-rms-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, cuda_rms>(
        graph::Op::norm, "norm.rms", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-norm-rms-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_rms_bf16>(
        graph::Op::norm, "norm.rms.bf16_store", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-norm-rms-bf16-gain-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_rms_bf16>(
        graph::Op::norm, "norm.rms.bf16_store", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-norm-rms-bf16-gain-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_rms_bf16>(
        graph::Op::norm, "norm.rms.bf16_store", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-norm-rms-bf16-gain-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, cuda_rms_bf16>(
        graph::Op::norm, "norm.rms.bf16_store", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-norm-rms-bf16-gain-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_l2>(
        graph::Op::norm, "norm.l2", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-norm-l2-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_l2>(
        graph::Op::norm, "norm.l2", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-norm-l2-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_l2>(
        graph::Op::norm, "norm.l2", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-norm-l2-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, cuda_l2>(
        graph::Op::norm, "norm.l2", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-norm-l2-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_gated_rms_swish>(
        graph::Op::norm, "norm.gated_rms.swish", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-norm-gated-rms-swish-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_gated_rms_swish>(
        graph::Op::norm, "norm.gated_rms.swish", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-norm-gated-rms-swish-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_gated_rms_swish>(
        graph::Op::norm, "norm.gated_rms.swish", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-norm-gated-rms-swish-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, cuda_gated_rms_swish>(
        graph::Op::norm, "norm.gated_rms.swish", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-norm-gated-rms-swish-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_gated_rms_sigmoid>(
        graph::Op::norm, "norm.gated_rms.sigmoid", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-norm-gated-rms-sigmoid-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_gated_rms_sigmoid>(
        graph::Op::norm, "norm.gated_rms.sigmoid", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-norm-gated-rms-sigmoid-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_gated_rms_sigmoid>(
        graph::Op::norm, "norm.gated_rms.sigmoid", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-norm-gated-rms-sigmoid-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, cuda_gated_rms_sigmoid>(
        graph::Op::norm, "norm.gated_rms.sigmoid", {"plain.f32", 1U}, device::ArchMask::sm120, "cuda-sm120-norm-gated-rms-sigmoid-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_add>(
        graph::Op::combine, "residual.add", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-pointwise-add-inplace-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_add>(
        graph::Op::combine, "residual.add", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-pointwise-add-inplace-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_add>(
        graph::Op::combine, "residual.add", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-pointwise-add-inplace-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, cuda_add>(
        graph::Op::combine, "residual.add", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-pointwise-add-inplace-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_mix_bank_readout, unpriced_single_launch, no_workspace>(
        graph::Op::mix, "residual.bank", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-residual-bank-softmax-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_mix_bank_readout, unpriced_single_launch, no_workspace>(
        graph::Op::mix, "residual.bank", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-residual-bank-softmax-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_mix_bank_readout, unpriced_single_launch, no_workspace>(
        graph::Op::mix, "residual.bank", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-residual-bank-softmax-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, cuda_mix_bank_readout, unpriced_single_launch, no_workspace>(
        graph::Op::mix, "residual.bank", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-residual-bank-softmax-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_mix_bank_readout_tiled, unpriced_single_launch, no_workspace>(
        graph::Op::mix, "residual.bank.tiled", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-residual-bank-softmax-tiled-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_select_pick_ordered>(
        graph::Op::select, "pick.ordered", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-pick-ordered-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_select_pick_ordered>(
        graph::Op::select, "pick.ordered", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-pick-ordered-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_select_pick_ordered>(
        graph::Op::select, "pick.ordered", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-pick-ordered-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, cuda_select_pick_ordered>(
        graph::Op::select, "pick.ordered", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-pick-ordered-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_select_pick_float>(
        graph::Op::select, "pick.float", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-pick-float-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_select_pick_float>(
        graph::Op::select, "pick.float", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-pick-float-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_select_pick_float>(
        graph::Op::select, "pick.float", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-pick-float-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, cuda_select_pick_float>(
        graph::Op::select, "pick.float", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-pick-float-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_select_pick_raw>(
        graph::Op::select, "pick.raw_float", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-pick-raw-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_select_pick_raw>(
        graph::Op::select, "pick.raw_float", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-pick-raw-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_select_pick_raw>(
        graph::Op::select, "pick.raw_float", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-pick-raw-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, cuda_select_pick_raw>(
        graph::Op::select, "pick.raw_float", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-pick-raw-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_select_pick_mask>(
        graph::Op::select, "pick.eligible_float", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-pick-mask-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_select_pick_mask>(
        graph::Op::select, "pick.eligible_float", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-pick-mask-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_select_pick_mask>(
        graph::Op::select, "pick.eligible_float", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-pick-mask-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, cuda_select_pick_mask>(
        graph::Op::select, "pick.eligible_float", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-pick-mask-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_select_score_relu_tree>(
        graph::Op::select, "score.relu_tree", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-relu-tree-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_select_score_relu_tree>(
        graph::Op::select, "score.relu_tree", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-relu-tree-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_select_score_relu_tree>(
        graph::Op::select, "score.relu_tree", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-relu-tree-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, cuda_select_score_relu_tree>(
        graph::Op::select, "score.relu_tree", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-relu-tree-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_select_score_weighted_fma>(
        graph::Op::select, "score.weighted_fma", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-fma-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_select_score_weighted_fma>(
        graph::Op::select, "score.weighted_fma", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-fma-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_select_score_weighted_fma>(
        graph::Op::select, "score.weighted_fma", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-fma-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, cuda_select_score_weighted_fma>(
        graph::Op::select, "score.weighted_fma", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-fma-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r1, cuda_select_score_weighted_bf16>(
        graph::Op::select, "score.weighted_bf16", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-bf16-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r2_8, cuda_select_score_weighted_bf16>(
        graph::Op::select, "score.weighted_bf16", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-bf16-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r9_32, cuda_select_score_weighted_bf16>(
        graph::Op::select, "score.weighted_bf16", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-bf16-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::tall, cuda_select_score_weighted_bf16>(
        graph::Op::select, "score.weighted_bf16", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-bf16-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r1, cuda_select_score_weighted_bf16x3>(
        graph::Op::select, "score.weighted_bf16x3", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-bf16x3-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r2_8, cuda_select_score_weighted_bf16x3>(
        graph::Op::select, "score.weighted_bf16x3", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-bf16x3-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r9_32, cuda_select_score_weighted_bf16x3>(
        graph::Op::select, "score.weighted_bf16x3", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-bf16x3-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::tall, cuda_select_score_weighted_bf16x3>(
        graph::Op::select, "score.weighted_bf16x3", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-bf16x3-v1", true),
    instance<OperandClass::i8_dp4a, RowsClass::r1, cuda_select_score_weighted_fp4>(
        graph::Op::select, "score.weighted_fp4", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-fp4-v1", true),
    instance<OperandClass::i8_dp4a, RowsClass::r2_8, cuda_select_score_weighted_fp4>(
        graph::Op::select, "score.weighted_fp4", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-fp4-v1", true),
    instance<OperandClass::i8_dp4a, RowsClass::r9_32, cuda_select_score_weighted_fp4>(
        graph::Op::select, "score.weighted_fp4", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-fp4-v1", true),
    instance<OperandClass::i8_dp4a, RowsClass::tall, cuda_select_score_weighted_fp4>(
        graph::Op::select, "score.weighted_fp4", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-fp4-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_select_score_block_max>(
        graph::Op::select, "score.block_max", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-block-max-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_select_score_block_max>(
        graph::Op::select, "score.block_max", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-block-max-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_select_score_block_max>(
        graph::Op::select, "score.block_max", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-block-max-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, cuda_select_score_block_max>(
        graph::Op::select, "score.block_max", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-block-max-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_select_score_block_max_tiled>(
        graph::Op::select, "score.block_max_tiled", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-block-max-tiled-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, cuda_select_score_block_max_tiled>(
        graph::Op::select, "score.block_max_tiled", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-block-max-tiled-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, cuda_select_score_block_max_tiled>(
        graph::Op::select, "score.block_max_tiled", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-block-max-tiled-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, cuda_select_score_block_max_tiled>(
        graph::Op::select, "score.block_max_tiled", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-block-max-tiled-v1", true),
    instance<OperandClass::fp8_mma, RowsClass::r1, cuda_select_score_weighted_fp8>(
        graph::Op::select, "score.weighted_fp8", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-fp8-v1", true),
    instance<OperandClass::fp8_mma, RowsClass::r2_8, cuda_select_score_weighted_fp8>(
        graph::Op::select, "score.weighted_fp8", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-fp8-v1", true),
    instance<OperandClass::fp8_mma, RowsClass::r9_32, cuda_select_score_weighted_fp8>(
        graph::Op::select, "score.weighted_fp8", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-fp8-v1", true),
    instance<OperandClass::fp8_mma, RowsClass::tall, cuda_select_score_weighted_fp8>(
        graph::Op::select, "score.weighted_fp8", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-select-score-weighted-fp8-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r1, cuda_decode_bf16_output_split, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "r1.bf16_image.output_split_round", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-bf16-r1-mma3-output-split-round-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r1, cuda_decode_controller_norms_down, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "residual.controller.norms_down", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-controller-norms-down-r1-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r1, cuda_decode_controller_gate_norm, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "residual.controller.gate_norm", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-controller-gate-norm-r1-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r1, cuda_decode_controller_site_norms_down, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "residual.controller.site.norms_down", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-controller-site-norms-down-r1-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r1, cuda_decode_controller_site_gate_norm, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "residual.controller.site.gate_norm", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-controller-site-gate-norm-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_embedding, unpriced_single_launch, workspace>(
        graph::Op::gather, "embedding.bf16_to_f32", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-embedding-bf16-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_rms, unpriced_single_launch, workspace>(
        graph::Op::norm, "rms.bf16_gain.f32_image", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-rms-bf16-image-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_kv_convolution, unpriced_single_launch, no_workspace>(
        graph::Op::store, "prepared.kv.convolution.bf16", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-prepared-kv-convolution-bf16-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_append_kv, unpriced_single_launch, workspace>(
        graph::Op::store, "prepared.kv.bf16", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-prepared-bf16-kv-step-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_prepared_flash, unpriced_single_launch, workspace>(
        graph::Op::attend, "prepared.flash.pad2.d128", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-prepared-flash-pad2-d128-v1", true),
    [] {
        auto e = instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_prepared_flash_split, unpriced_single_launch, workspace>(
        graph::Op::attend, "prepared.flash.split.d128", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-prepared-flash-decode-split-d128-v1", true);
        e.exact = lever::Exactness::bit_changing;
        return e;
    }(),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_finite, unpriced_single_launch, workspace>(
        graph::Op::elementwise, "prepared.finite_check", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-prepared-finite-check-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_convolution, unpriced_single_launch, workspace>(
        graph::Op::elementwise, "causal_convolution.decode", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-causal-convolution-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_clip, unpriced_single_launch, workspace>(
        graph::Op::norm, "head_clip.bf16", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-head-clip-bf16-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_normalize, unpriced_single_launch, workspace>(
        graph::Op::norm, "residual.bank", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-residual-bank-norm-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_add, unpriced_single_launch, workspace>(
        graph::Op::combine, "residual.add.out_of_place", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-residual-add-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_controller, unpriced_single_launch, workspace>(
        graph::Op::combine, "residual.controller", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-residual-controller-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_round_bf16, unpriced_single_launch, workspace>(
        graph::Op::elementwise, "bf16.round", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-pointwise-bf16-round-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_sigmoid, unpriced_single_launch, workspace>(
        graph::Op::elementwise, "bf16.sigmoid_product", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-pointwise-bf16-sigmoid-product-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_softcap, unpriced_single_launch, workspace>(
        graph::Op::elementwise, "bf16.softcap", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-pointwise-bf16-softcap-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_relative, unpriced_single_launch, workspace>(
        graph::Op::linear, "relative.bf16.d16", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-relative-bf16-d16-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_dense_fp32, unpriced_single_launch, workspace>(
        graph::Op::linear, "r1.bf16_image.group", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-bf16-r1-fp32-group-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r1, cuda_decode_dense_mma3, unpriced_single_launch, workspace>(
        graph::Op::linear, "r1.bf16_image.group", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-bf16-r1-mma3-group-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r1, cuda_decode_independent, unpriced_single_launch, workspace>(
        graph::Op::linear, "r1.bf16_image.independent", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-bf16-r1-mma3-independent-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r1, cuda_decode_dense_round, unpriced_single_launch, workspace>(
        graph::Op::linear, "r1.bf16_image.group_round", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-bf16-r1-mma3-group-round-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_pair_norm, unpriced_single_launch, workspace>(
        graph::Op::norm, "residual.controller_pair", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-controller-pair-norm-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_bank_batch, unpriced_single_launch, no_workspace>(
        graph::Op::mix, "residual.bank.batch", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-residual-bank-batch-tiled-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_transition, unpriced_single_launch, no_workspace>(
        graph::Op::mix, "residual.transition", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-residual-transition-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_gate_up_nvfp4, unpriced_single_launch, workspace>(
        graph::Op::linear, "microscaled.packed_gate_up.k8", {"nvidia.nvfp4", 1U}, device::ArchMask::sm120, "cuda-sm120-packed-nvfp4-gate-up-r1-k8-pdl-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_gate_up_mxfp8, unpriced_single_launch, workspace>(
        graph::Op::linear, "microscaled.packed_gate_up.k8", {"block.mxfp8.e4m3-e8m0.g32", 1U}, device::ArchMask::sm120, "cuda-sm120-packed-mxfp8-gate-up-r1-k8-pdl-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_down_combine_nvfp4, unpriced_single_launch, workspace>(
        graph::Op::combine, "microscaled.packed_down_combine.k8", {"nvidia.nvfp4", 1U}, device::ArchMask::sm120, "cuda-sm120-packed-nvfp4-down-combine-r1-k8-pdl-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_down_combine_mxfp8, unpriced_single_launch, workspace>(
        graph::Op::combine, "microscaled.packed_down_combine.k8", {"block.mxfp8.e4m3-e8m0.g32", 1U}, device::ArchMask::sm120, "cuda-sm120-packed-mxfp8-down-combine-r1-k8-pdl-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_pick_part, unpriced_single_launch, workspace>(
        graph::Op::argmax, "greedy.partial", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-greedy-partial-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_pick_final, unpriced_single_launch, workspace>(
        graph::Op::argmax, "greedy.final", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-greedy-final-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_dense_fp32_round, unpriced_single_launch, workspace>(
        graph::Op::linear, "r1.bf16_image.fp32_round", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-bf16-r1-fp32-round-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_dense_fp32_softcap, unpriced_single_launch, workspace>(
        graph::Op::linear, "r1.bf16_image.fp32_softcap", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-bf16-r1-fp32-softcap-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_convolution_round, unpriced_single_launch, workspace>(
        graph::Op::elementwise, "causal_convolution.decode_round", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-causal-convolution-round-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_embedding_q8, unpriced_single_launch, workspace>(
        graph::Op::gather, "embedding.q8_to_f32", {"gguf.q8_0", 1U}, device::ArchMask::sm120, "cuda-sm120-embedding-q8-r1-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r1, cuda_decode_gate_up_mma3, unpriced_single_launch, workspace>(
        graph::Op::linear, "rows.gate_up_silu", {"gguf.q8_0", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-gate-up-mma3-r1-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r1, cuda_decode_gate_up_mma3, unpriced_single_launch, workspace>(
        graph::Op::linear, "rows.gate_up_silu", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-dense-gate-up-mma3-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_rope, unpriced_single_launch, workspace>(
        graph::Op::elementwise, "rope.device_position", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-rope-device-position-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_kv_store, unpriced_single_launch, workspace>(
        graph::Op::store, "kv.bf16.linear", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-kv-store-bf16-linear-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_pick_part_pdl, unpriced_single_launch, workspace>(
        graph::Op::argmax, "greedy.partial.pdl", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-greedy-partial-pdl-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_pick_final_pdl_index, unpriced_single_launch, workspace>(
        graph::Op::argmax, "greedy.final.pdl_index", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-greedy-final-pdl-index-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_gdn_convolution, unpriced_single_launch, workspace>(
        graph::Op::elementwise, "gdn.convolution.parity", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-gdn-convolution-parity-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_gdn_recurrence, unpriced_single_launch, workspace>(
        graph::Op::elementwise, "gdn.recurrence.parity", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-gdn-recurrence-parity-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_attention_scores, unpriced_single_launch, workspace>(
        graph::Op::attend, "attention.decode.bf16.scores", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-attention-decode-bf16-scores-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_attention_values, unpriced_single_launch, workspace>(
        graph::Op::attend, "attention.decode.bf16.values", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-attention-decode-bf16-values-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_attention_combine, unpriced_single_launch, workspace>(
        graph::Op::combine, "attention.decode.bf16.combine", {"", 0U}, device::ArchMask::sm120, "cuda-sm120-attention-decode-bf16-combine-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_moer_pipe_gate_up_nvfp4, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "microscaled.packed_gate_up.k8.pipe", {"nvidia.nvfp4", 1U}, device::ArchMask::sm120, "cuda-sm120-packed-nvfp4-gate-up-r1-k8-pipe-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_moer_pipe_gate_up_mxfp8, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "microscaled.packed_gate_up.k8.pipe", {"block.mxfp8.e4m3-e8m0.g32", 1U}, device::ArchMask::sm120, "cuda-sm120-packed-mxfp8-gate-up-r1-k8-pipe-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_moer_pipe_down_combine_nvfp4, unpriced_single_launch, no_workspace>(
        graph::Op::combine, "microscaled.packed_down_combine.k8.pipe", {"nvidia.nvfp4", 1U}, device::ArchMask::sm120, "cuda-sm120-packed-nvfp4-down-combine-r1-k8-pipe-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_moer_pipe_down_combine_mxfp8, unpriced_single_launch, no_workspace>(
        graph::Op::combine, "microscaled.packed_down_combine.k8.pipe", {"block.mxfp8.e4m3-e8m0.g32", 1U}, device::ArchMask::sm120, "cuda-sm120-packed-mxfp8-down-combine-r1-k8-pipe-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_down_combine_tail_nvfp4, unpriced_single_launch, workspace>(
        graph::Op::combine, "microscaled.packed_down_combine_tail.k8", {"nvidia.nvfp4", 1U}, device::ArchMask::sm120, "cuda-sm120-packed-nvfp4-down-combine-conv4-residual-r1-k8-pdl-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, cuda_decode_down_combine_tail_mxfp8, unpriced_single_launch, workspace>(
        graph::Op::combine, "microscaled.packed_down_combine_tail.k8", {"block.mxfp8.e4m3-e8m0.g32", 1U}, device::ArchMask::sm120, "cuda-sm120-packed-mxfp8-down-combine-conv4-residual-r1-k8-pdl-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r1, cuda_tall_bf16>(
        graph::Op::linear, "tall", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-bf16-three-term-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r2_8, cuda_tall_bf16>(
        graph::Op::linear, "tall", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-bf16-three-term-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r9_32, cuda_tall_bf16>(
        graph::Op::linear, "tall", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-bf16-three-term-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::tall, cuda_tall_bf16>(
        graph::Op::linear, "tall", {"plain.bf16", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-bf16-three-term-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r1, cuda_tall_q8_bf16>(
        graph::Op::linear, "tall", {"gguf.q8_0", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-q8-bf16-group-fold-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r2_8, cuda_tall_q8_bf16>(
        graph::Op::linear, "tall", {"gguf.q8_0", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-q8-bf16-group-fold-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::r9_32, cuda_tall_q8_bf16>(
        graph::Op::linear, "tall", {"gguf.q8_0", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-q8-bf16-group-fold-v1", true),
    instance<OperandClass::bf16_mma, RowsClass::tall, cuda_tall_q8_bf16>(
        graph::Op::linear, "tall", {"gguf.q8_0", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-q8-bf16-group-fold-v1", true),
    instance<OperandClass::f16_mma, RowsClass::r1, cuda_tall_nvfp4_f16>(
        graph::Op::linear, "tall", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-nvfp4-expanded-f16-v1", true),
    instance<OperandClass::f16_mma, RowsClass::r2_8, cuda_tall_nvfp4_f16>(
        graph::Op::linear, "tall", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-nvfp4-expanded-f16-v1", true),
    instance<OperandClass::f16_mma, RowsClass::r9_32, cuda_tall_nvfp4_f16>(
        graph::Op::linear, "tall", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-nvfp4-expanded-f16-v1", true),
    instance<OperandClass::f16_mma, RowsClass::tall, cuda_tall_nvfp4_f16>(
        graph::Op::linear, "tall", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-nvfp4-expanded-f16-v1", true),
    [] {
        auto e = instance<OperandClass::fp8_mma, RowsClass::r1, cuda_tall_nvfp4_fp8>(
        graph::Op::linear, "tall", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-nvfp4-expanded-e4m3-v1", true);
        e.exact = lever::Exactness::bit_changing;
        return e;
    }(),
    [] {
        auto e = instance<OperandClass::fp8_mma, RowsClass::r2_8, cuda_tall_nvfp4_fp8>(
        graph::Op::linear, "tall", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-nvfp4-expanded-e4m3-v1", true);
        e.exact = lever::Exactness::bit_changing;
        return e;
    }(),
    [] {
        auto e = instance<OperandClass::fp8_mma, RowsClass::r9_32, cuda_tall_nvfp4_fp8>(
        graph::Op::linear, "tall", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-nvfp4-expanded-e4m3-v1", true);
        e.exact = lever::Exactness::bit_changing;
        return e;
    }(),
    [] {
        auto e = instance<OperandClass::fp8_mma, RowsClass::tall, cuda_tall_nvfp4_fp8>(
        graph::Op::linear, "tall", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-nvfp4-expanded-e4m3-v1", true);
        e.exact = lever::Exactness::bit_changing;
        return e;
    }(),
    [] {
        auto e = instance<OperandClass::fp4_mma, RowsClass::r1, cuda_tall_nvfp4_fp4, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "tall", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-nvfp4-tile-mma-f32-v1", true);
        e.exact = lever::Exactness::bit_changing;
        return e;
    }(),
    [] {
        auto e = instance<OperandClass::fp4_mma, RowsClass::r2_8, cuda_tall_nvfp4_fp4, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "tall", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-nvfp4-tile-mma-f32-v1", true);
        e.exact = lever::Exactness::bit_changing;
        return e;
    }(),
    [] {
        auto e = instance<OperandClass::fp4_mma, RowsClass::r9_32, cuda_tall_nvfp4_fp4, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "tall", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-nvfp4-tile-mma-f32-v1", true);
        e.exact = lever::Exactness::bit_changing;
        return e;
    }(),
    [] {
        auto e = instance<OperandClass::fp4_mma, RowsClass::tall, cuda_tall_nvfp4_fp4, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "tall", {"gguf.nvfp4_tile.strix", 1U}, device::ArchMask::sm120, "cuda-sm120-tall-nvfp4-tile-mma-f32-v1", true);
        e.exact = lever::Exactness::bit_changing;
        return e;
    }(),
};

constexpr KernelEntry hip_entries[] = {
    instance<OperandClass::f32_fma, RowsClass::r1, hip_dense_linear>(
        graph::Op::linear, "rows", {"plain.bf16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-direct-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, hip_dense_linear>(
        graph::Op::linear, "rows", {"plain.bf16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-direct-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, hip_dense_linear>(
        graph::Op::linear, "rows", {"plain.bf16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-direct-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_fma_rows>(
        graph::Op::linear, "rows.column", {"plain.f16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-column-pipe128-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, hip_fma_rows>(
        graph::Op::linear, "rows.column", {"plain.f16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-column-pipe128-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, hip_fma_rows>(
        graph::Op::linear, "rows.column", {"plain.f16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-column-pipe128-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_fma_rows>(
        graph::Op::linear, "rows.column", {"plain.bf16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-column-pipe128-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, hip_fma_rows>(
        graph::Op::linear, "rows.column", {"plain.bf16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-column-pipe128-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, hip_fma_rows>(
        graph::Op::linear, "rows.column", {"plain.bf16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-column-pipe128-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_fma_rows>(
        graph::Op::linear, "rows.column", {"plain.f32", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-column-pipe128-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, hip_fma_rows>(
        graph::Op::linear, "rows.column", {"plain.f32", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-column-pipe128-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, hip_fma_rows>(
        graph::Op::linear, "rows.column", {"plain.f32", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-column-pipe128-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_q8_gemv>(
        graph::Op::linear, "rows", {"gguf.q8_0", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-q8-fp32-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_rms_bf16>(
        graph::Op::norm, "norm.rms.bf16_store", {"plain.bf16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-norm-rms-bf16-store-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, hip_rms_bf16>(
        graph::Op::norm, "norm.rms.bf16_store", {"plain.bf16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-norm-rms-bf16-store-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, hip_rms_bf16>(
        graph::Op::norm, "norm.rms.bf16_store", {"plain.bf16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-norm-rms-bf16-store-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, hip_rms_bf16>(
        graph::Op::norm, "norm.rms.bf16_store", {"plain.bf16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-norm-rms-bf16-store-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_add>(
        graph::Op::combine, "residual.add", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-pointwise-add-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, hip_add>(
        graph::Op::combine, "residual.add", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-pointwise-add-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, hip_add>(
        graph::Op::combine, "residual.add", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-pointwise-add-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, hip_add>(
        graph::Op::combine, "residual.add", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-pointwise-add-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_swiglu>(
        graph::Op::elementwise, "act.swiglu", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-pointwise-swiglu-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r2_8, hip_swiglu>(
        graph::Op::elementwise, "act.swiglu", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-pointwise-swiglu-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r9_32, hip_swiglu>(
        graph::Op::elementwise, "act.swiglu", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-pointwise-swiglu-v1", true),
    instance<OperandClass::f32_fma, RowsClass::tall, hip_swiglu>(
        graph::Op::elementwise, "act.swiglu", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-pointwise-swiglu-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_embedding_bf16, unpriced_single_launch, no_workspace>(
        graph::Op::gather, "embedding", {"plain.bf16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-embedding-bf16-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_rms_f32, unpriced_single_launch, no_workspace>(
        graph::Op::norm, "norm.rms", {"plain.f32", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-norm-rms-f32-gain-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_rows_bf16, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "rows.fma_bf16", {"plain.bf16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-fma-bf16-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_rows_heads_q8, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "rows.heads", {"gguf.q8_0", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-heads-q8-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_head_q8, unpriced_single_launch, no_workspace>(
        graph::Op::head, "head.rows", {"gguf.q8_0", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-head-rows-q8-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_head_bf16_softcap, unpriced_single_launch, no_workspace>(
        graph::Op::head, "head.bf16_softcap", {"plain.bf16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-head-bf16-softcap-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_message_rms, unpriced_single_launch, no_workspace>(
        graph::Op::norm, "message_rms", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-mix-message-rms-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_bank_mix, unpriced_single_launch, no_workspace>(
        graph::Op::mix, "residual_bank", {"plain.f32", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-mix-residual-bank-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_bank_controller, unpriced_single_launch, no_workspace>(
        graph::Op::mix, "message_bank", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-mix-message-bank-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_mix_add, unpriced_single_launch, no_workspace>(
        graph::Op::combine, "residual.add_mix", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-mix-add-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_mix_add_round, unpriced_single_launch, no_workspace>(
        graph::Op::combine, "residual.add_round_bf16", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-mix-add-round-bf16-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_convolution, unpriced_single_launch, no_workspace>(
        graph::Op::elementwise, "conv4", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-conv4-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_kv_append, unpriced_single_launch, no_workspace>(
        graph::Op::elementwise, "conv4.clip.kv_append", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-prepared-gqa-kv-append-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_prepared_gqa, unpriced_single_launch, no_workspace>(
        graph::Op::attend, "prepared_gqa", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-prepared-gqa-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_route_wave, unpriced_single_launch, no_workspace>(
        graph::Op::route, "top_k", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-route-wave-top-k-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_route_wave, unpriced_single_launch, no_workspace>(
        graph::Op::route, "top_k", {"plain.f32", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-route-wave-top-k-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_gate_up_microscaled, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "microscaled.packed_gate_up.k8", {"nvidia.nvfp4", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-packed-microscaled-gate-up-k8-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_gate_up_microscaled, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "microscaled.packed_gate_up.k8", {"block.mxfp8.e4m3-e8m0.g32", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-packed-microscaled-gate-up-k8-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_down_combine_microscaled, unpriced_single_launch, no_workspace>(
        graph::Op::combine, "microscaled.packed_down_combine.k8", {"nvidia.nvfp4", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-packed-microscaled-down-combine-k8-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_down_combine_microscaled, unpriced_single_launch, no_workspace>(
        graph::Op::combine, "microscaled.packed_down_combine.k8", {"block.mxfp8.e4m3-e8m0.g32", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-packed-microscaled-down-combine-k8-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_gate_up_q4k_a8, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "q4k_a8.gate_up", {"gguf.q4_k", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-q4k-a8-gate-up-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_gate_up_q4k_a8, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "q4k_a8.gate_up", {"strix.int4_g128", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-q4k-a8-gate-up-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_down_q4k_a8, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "q4k_a8.down", {"gguf.q4_k", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-q4k-a8-down-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_down_q4k_a8, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "q4k_a8.down", {"gguf.q6_k", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-q4k-a8-down-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_down_q4k_a8, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "q4k_a8.down", {"strix.int4_g128", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-q4k-a8-down-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_moe_combine, unpriced_single_launch, no_workspace>(
        graph::Op::combine, "moe.bf16_steps", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-moe-combine-bf16-steps-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_hc_mixes, unpriced_single_launch, no_workspace>(
        graph::Op::mix, "hyper_connection", {"plain.f32", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-hc-mixes-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_hc_collapse, unpriced_single_launch, no_workspace>(
        graph::Op::combine, "hc.collapse", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-hc-collapse-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_hc_expand, unpriced_single_launch, no_workspace>(
        graph::Op::combine, "hc.expand", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-hc-expand-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_rope, unpriced_single_launch, no_workspace>(
        graph::Op::elementwise, "rope", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-rope-bf16-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_group_select, unpriced_single_launch, no_workspace>(
        graph::Op::select, "group_top_k", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-group-select-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_sparse_flash, unpriced_single_launch, no_workspace>(
        graph::Op::attend, "mla.sparse", {"plain.f32", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-mla-sparse-flash-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_window_flash, unpriced_single_launch, no_workspace>(
        graph::Op::attend, "mla.window", {"plain.f32", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-mla-window-flash-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_round_bf16, unpriced_single_launch, no_workspace>(
        graph::Op::elementwise, "round_bf16", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-round-bf16-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_sigmoid_gate, unpriced_single_launch, no_workspace>(
        graph::Op::elementwise, "sigmoid_gate", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-sigmoid-gate-bf16-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_swiglu, unpriced_single_launch, no_workspace>(
        graph::Op::elementwise, "act.swiglu.bf16", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-swiglu-bf16-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_engram_prep, unpriced_single_launch, no_workspace>(
        graph::Op::elementwise, "engram.row_prep", {"plain.f32", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-engram-row-prep-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_engram_inject, unpriced_single_launch, no_workspace>(
        graph::Op::inject, "engram.normalized_bf16", {"plain.f32", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-engram-inject-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_greedy, unpriced_single_launch, no_workspace>(
        graph::Op::argmax, "greedy", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-greedy-index-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_embedding_copies, unpriced_single_launch, no_workspace>(
        graph::Op::gather, "embedding.copies", {"gguf.q8_0", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-embedding-rows-copies-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_embedding_copies, unpriced_single_launch, no_workspace>(
        graph::Op::gather, "embedding.copies", {"plain.bf16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-embedding-rows-copies-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_dense_rows, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "rows.dense", {"plain.f32", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-launcher-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_dense_rows, unpriced_single_launch, no_workspace>(
        graph::Op::linear, "rows.dense", {"plain.bf16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-dense-rows-launcher-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_head_dense_bf16, unpriced_single_launch, no_workspace>(
        graph::Op::head, "head.rows", {"plain.bf16", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-head-dense-rows-bf16-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_cache_store, unpriced_single_launch, no_workspace>(
        graph::Op::store, "cache_rows", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-cache-rows-store-bf16-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_group_pool_q8, unpriced_single_launch, no_workspace>(
        graph::Op::combine, "group_pool", {"gguf.q8_0", 1U}, device::ArchMask::gfx1151, "hip-gfx1151-group-pool-q8-ape-r1-v1", true),
    instance<OperandClass::f32_fma, RowsClass::r1, hip_decode_group_score, unpriced_single_launch, no_workspace>(
        graph::Op::select, "group_score", {"", 0U}, device::ArchMask::gfx1151, "hip-gfx1151-group-score-scan-r1-v1", true),
};

constexpr TargetRange cuda_targets[] = {
    {0U, 9U, device::ArchMask::sm89, "cuda-sm89-dense-rows-fp32-v1"},
    {0U, 9U, device::ArchMask::sm121, "cuda-sm121-dense-rows-fp32-v1"},
    {9U, 18U, device::ArchMask::sm89, "cuda-sm89-dense-rows-multi-fp32-v1"},
    {9U, 18U, device::ArchMask::sm121, "cuda-sm121-dense-rows-multi-fp32-v1"},
    {18U, 24U, device::ArchMask::sm89, "cuda-sm89-dense-rows-mma3-v1"},
    {18U, 24U, device::ArchMask::sm121, "cuda-sm121-dense-rows-mma3-v1"},
    {24U, 27U, device::ArchMask::sm121, "cuda-sm121-nvfp4-rows-w4a16-v1"},
    {27U, 30U, device::ArchMask::sm121, "cuda-sm121-nvfp4-rows-multi-w4a16-v1"},
    {30U, 34U, device::ArchMask::sm89, "cuda-sm89-norm-rms-v1"},
    {30U, 34U, device::ArchMask::sm121, "cuda-sm121-norm-rms-v1"},
    {34U, 38U, device::ArchMask::sm89, "cuda-sm89-norm-rms-bf16-gain-v1"},
    {34U, 38U, device::ArchMask::sm121, "cuda-sm121-norm-rms-bf16-gain-v1"},
    {38U, 42U, device::ArchMask::sm89, "cuda-sm89-norm-l2-v1"},
    {38U, 42U, device::ArchMask::sm121, "cuda-sm121-norm-l2-v1"},
    {42U, 46U, device::ArchMask::sm89, "cuda-sm89-norm-gated-rms-swish-v1"},
    {42U, 46U, device::ArchMask::sm121, "cuda-sm121-norm-gated-rms-swish-v1"},
    {46U, 50U, device::ArchMask::sm89, "cuda-sm89-norm-gated-rms-sigmoid-v1"},
    {46U, 50U, device::ArchMask::sm121, "cuda-sm121-norm-gated-rms-sigmoid-v1"},
    {50U, 54U, device::ArchMask::sm89, "cuda-sm89-pointwise-add-inplace-v1"},
    {50U, 54U, device::ArchMask::sm121, "cuda-sm121-pointwise-add-inplace-v1"},
    {54U, 58U, device::ArchMask::sm89, "cuda-sm89-residual-bank-softmax-v1"},
    {54U, 58U, device::ArchMask::sm121, "cuda-sm121-residual-bank-softmax-v1"},
    {58U, 59U, device::ArchMask::sm89, "cuda-sm89-residual-bank-softmax-tiled-r1-v1"},
    {58U, 59U, device::ArchMask::sm121, "cuda-sm121-residual-bank-softmax-tiled-r1-v1"},
    {59U, 63U, device::ArchMask::sm89, "cuda-sm89-select-pick-ordered-v1"},
    {59U, 63U, device::ArchMask::sm121, "cuda-sm121-select-pick-ordered-v1"},
    {63U, 67U, device::ArchMask::sm89, "cuda-sm89-select-pick-float-v1"},
    {63U, 67U, device::ArchMask::sm121, "cuda-sm121-select-pick-float-v1"},
    {67U, 71U, device::ArchMask::sm89, "cuda-sm89-select-pick-raw-v1"},
    {67U, 71U, device::ArchMask::sm121, "cuda-sm121-select-pick-raw-v1"},
    {71U, 75U, device::ArchMask::sm89, "cuda-sm89-select-pick-mask-v1"},
    {71U, 75U, device::ArchMask::sm121, "cuda-sm121-select-pick-mask-v1"},
    {75U, 79U, device::ArchMask::sm89, "cuda-sm89-select-score-relu-tree-v1"},
    {75U, 79U, device::ArchMask::sm121, "cuda-sm121-select-score-relu-tree-v1"},
    {79U, 83U, device::ArchMask::sm89, "cuda-sm89-select-score-weighted-fma-v1"},
    {79U, 83U, device::ArchMask::sm121, "cuda-sm121-select-score-weighted-fma-v1"},
    {83U, 87U, device::ArchMask::sm89, "cuda-sm89-select-score-weighted-bf16-v1"},
    {83U, 87U, device::ArchMask::sm121, "cuda-sm121-select-score-weighted-bf16-v1"},
    {87U, 91U, device::ArchMask::sm89, "cuda-sm89-select-score-weighted-bf16x3-v1"},
    {87U, 91U, device::ArchMask::sm121, "cuda-sm121-select-score-weighted-bf16x3-v1"},
    {91U, 95U, device::ArchMask::sm89, "cuda-sm89-select-score-weighted-fp4-v1"},
    {91U, 95U, device::ArchMask::sm121, "cuda-sm121-select-score-weighted-fp4-v1"},
    {95U, 99U, device::ArchMask::sm89, "cuda-sm89-select-score-block-max-v1"},
    {95U, 99U, device::ArchMask::sm121, "cuda-sm121-select-score-block-max-v1"},
    {99U, 103U, device::ArchMask::sm89, "cuda-sm89-select-score-block-max-tiled-v1"},
    {99U, 103U, device::ArchMask::sm121, "cuda-sm121-select-score-block-max-tiled-v1"},
    {103U, 107U, device::ArchMask::sm89, "cuda-sm89-select-score-weighted-fp8-v1"},
    {103U, 107U, device::ArchMask::sm121, "cuda-sm121-select-score-weighted-fp8-v1"},
    {107U, 108U, device::ArchMask::sm89, "cuda-sm89-bf16-r1-mma3-output-split-round-v1"},
    {107U, 108U, device::ArchMask::sm121, "cuda-sm121-bf16-r1-mma3-output-split-round-v1"},
    {108U, 109U, device::ArchMask::sm89, "cuda-sm89-controller-norms-down-r1-v1"},
    {108U, 109U, device::ArchMask::sm121, "cuda-sm121-controller-norms-down-r1-v1"},
    {109U, 110U, device::ArchMask::sm89, "cuda-sm89-controller-gate-norm-r1-v1"},
    {109U, 110U, device::ArchMask::sm121, "cuda-sm121-controller-gate-norm-r1-v1"},
    {110U, 111U, device::ArchMask::sm89, "cuda-sm89-controller-site-norms-down-r1-v1"},
    {110U, 111U, device::ArchMask::sm121, "cuda-sm121-controller-site-norms-down-r1-v1"},
    {111U, 112U, device::ArchMask::sm89, "cuda-sm89-controller-site-gate-norm-r1-v1"},
    {111U, 112U, device::ArchMask::sm121, "cuda-sm121-controller-site-gate-norm-r1-v1"},
    {112U, 113U, device::ArchMask::sm89, "cuda-sm89-embedding-bf16-r1-v1"},
    {112U, 113U, device::ArchMask::sm121, "cuda-sm121-embedding-bf16-r1-v1"},
    {113U, 114U, device::ArchMask::sm89, "cuda-sm89-rms-bf16-image-r1-v1"},
    {113U, 114U, device::ArchMask::sm121, "cuda-sm121-rms-bf16-image-r1-v1"},
    {114U, 115U, device::ArchMask::sm89, "cuda-sm89-prepared-kv-convolution-bf16-v1"},
    {114U, 115U, device::ArchMask::sm121, "cuda-sm121-prepared-kv-convolution-bf16-v1"},
    {115U, 116U, device::ArchMask::sm89, "cuda-sm89-prepared-bf16-kv-step-v1"},
    {115U, 116U, device::ArchMask::sm121, "cuda-sm121-prepared-bf16-kv-step-v1"},
    {116U, 117U, device::ArchMask::sm89, "cuda-sm89-prepared-flash-pad2-d128-v1"},
    {116U, 117U, device::ArchMask::sm121, "cuda-sm121-prepared-flash-pad2-d128-v1"},
    {117U, 118U, device::ArchMask::sm89, "cuda-sm89-prepared-flash-decode-split-d128-v1"},
    {117U, 118U, device::ArchMask::sm121, "cuda-sm121-prepared-flash-decode-split-d128-v1"},
    {118U, 119U, device::ArchMask::sm89, "cuda-sm89-prepared-finite-check-v1"},
    {118U, 119U, device::ArchMask::sm121, "cuda-sm121-prepared-finite-check-v1"},
    {119U, 120U, device::ArchMask::sm89, "cuda-sm89-causal-convolution-r1-v1"},
    {119U, 120U, device::ArchMask::sm121, "cuda-sm121-causal-convolution-r1-v1"},
    {120U, 121U, device::ArchMask::sm89, "cuda-sm89-head-clip-bf16-r1-v1"},
    {120U, 121U, device::ArchMask::sm121, "cuda-sm121-head-clip-bf16-r1-v1"},
    {121U, 122U, device::ArchMask::sm89, "cuda-sm89-residual-bank-norm-r1-v1"},
    {121U, 122U, device::ArchMask::sm121, "cuda-sm121-residual-bank-norm-r1-v1"},
    {122U, 123U, device::ArchMask::sm89, "cuda-sm89-residual-add-r1-v1"},
    {122U, 123U, device::ArchMask::sm121, "cuda-sm121-residual-add-r1-v1"},
    {123U, 124U, device::ArchMask::sm89, "cuda-sm89-residual-controller-r1-v1"},
    {123U, 124U, device::ArchMask::sm121, "cuda-sm121-residual-controller-r1-v1"},
    {124U, 125U, device::ArchMask::sm89, "cuda-sm89-pointwise-bf16-round-v1"},
    {124U, 125U, device::ArchMask::sm121, "cuda-sm121-pointwise-bf16-round-v1"},
    {125U, 126U, device::ArchMask::sm89, "cuda-sm89-pointwise-bf16-sigmoid-product-v1"},
    {125U, 126U, device::ArchMask::sm121, "cuda-sm121-pointwise-bf16-sigmoid-product-v1"},
    {126U, 127U, device::ArchMask::sm89, "cuda-sm89-pointwise-bf16-softcap-v1"},
    {126U, 127U, device::ArchMask::sm121, "cuda-sm121-pointwise-bf16-softcap-v1"},
    {127U, 128U, device::ArchMask::sm89, "cuda-sm89-relative-bf16-d16-v1"},
    {127U, 128U, device::ArchMask::sm121, "cuda-sm121-relative-bf16-d16-v1"},
    {128U, 129U, device::ArchMask::sm89, "cuda-sm89-bf16-r1-fp32-group-v1"},
    {128U, 129U, device::ArchMask::sm121, "cuda-sm121-bf16-r1-fp32-group-v1"},
    {129U, 130U, device::ArchMask::sm89, "cuda-sm89-bf16-r1-mma3-group-v1"},
    {129U, 130U, device::ArchMask::sm121, "cuda-sm121-bf16-r1-mma3-group-v1"},
    {130U, 131U, device::ArchMask::sm89, "cuda-sm89-bf16-r1-mma3-independent-v1"},
    {130U, 131U, device::ArchMask::sm121, "cuda-sm121-bf16-r1-mma3-independent-v1"},
    {131U, 132U, device::ArchMask::sm89, "cuda-sm89-bf16-r1-mma3-group-round-v1"},
    {131U, 132U, device::ArchMask::sm121, "cuda-sm121-bf16-r1-mma3-group-round-v1"},
    {132U, 133U, device::ArchMask::sm89, "cuda-sm89-controller-pair-norm-r1-v1"},
    {132U, 133U, device::ArchMask::sm121, "cuda-sm121-controller-pair-norm-r1-v1"},
    {133U, 134U, device::ArchMask::sm89, "cuda-sm89-residual-bank-batch-tiled-r1-v1"},
    {133U, 134U, device::ArchMask::sm121, "cuda-sm121-residual-bank-batch-tiled-r1-v1"},
    {134U, 135U, device::ArchMask::sm89, "cuda-sm89-residual-transition-r1-v1"},
    {134U, 135U, device::ArchMask::sm121, "cuda-sm121-residual-transition-r1-v1"},
    {135U, 136U, device::ArchMask::sm121, "cuda-sm121-packed-nvfp4-gate-up-r1-k8-pdl-v1"},
    {136U, 137U, device::ArchMask::sm121, "cuda-sm121-packed-mxfp8-gate-up-r1-k8-pdl-v1"},
    {137U, 138U, device::ArchMask::sm121, "cuda-sm121-packed-nvfp4-down-combine-r1-k8-pdl-v1"},
    {138U, 139U, device::ArchMask::sm121, "cuda-sm121-packed-mxfp8-down-combine-r1-k8-pdl-v1"},
    {139U, 140U, device::ArchMask::sm89, "cuda-sm89-greedy-partial-r1-v1"},
    {139U, 140U, device::ArchMask::sm121, "cuda-sm121-greedy-partial-r1-v1"},
    {140U, 141U, device::ArchMask::sm89, "cuda-sm89-greedy-final-r1-v1"},
    {140U, 141U, device::ArchMask::sm121, "cuda-sm121-greedy-final-r1-v1"},
    {141U, 142U, device::ArchMask::sm89, "cuda-sm89-bf16-r1-fp32-round-v1"},
    {141U, 142U, device::ArchMask::sm121, "cuda-sm121-bf16-r1-fp32-round-v1"},
    {142U, 143U, device::ArchMask::sm89, "cuda-sm89-bf16-r1-fp32-softcap-v1"},
    {142U, 143U, device::ArchMask::sm121, "cuda-sm121-bf16-r1-fp32-softcap-v1"},
    {143U, 144U, device::ArchMask::sm89, "cuda-sm89-causal-convolution-round-r1-v1"},
    {143U, 144U, device::ArchMask::sm121, "cuda-sm121-causal-convolution-round-r1-v1"},
    {144U, 145U, device::ArchMask::sm89, "cuda-sm89-embedding-q8-r1-v1"},
    {144U, 145U, device::ArchMask::sm121, "cuda-sm121-embedding-q8-r1-v1"},
    {145U, 147U, device::ArchMask::sm89, "cuda-sm89-dense-gate-up-mma3-r1-v1"},
    {145U, 147U, device::ArchMask::sm121, "cuda-sm121-dense-gate-up-mma3-r1-v1"},
    {147U, 148U, device::ArchMask::sm89, "cuda-sm89-rope-device-position-r1-v1"},
    {147U, 148U, device::ArchMask::sm121, "cuda-sm121-rope-device-position-r1-v1"},
    {148U, 149U, device::ArchMask::sm89, "cuda-sm89-kv-store-bf16-linear-r1-v1"},
    {148U, 149U, device::ArchMask::sm121, "cuda-sm121-kv-store-bf16-linear-r1-v1"},
    {149U, 150U, device::ArchMask::sm121, "cuda-sm121-greedy-partial-pdl-r1-v1"},
    {150U, 151U, device::ArchMask::sm121, "cuda-sm121-greedy-final-pdl-index-r1-v1"},
    {151U, 152U, device::ArchMask::sm89, "cuda-sm89-gdn-convolution-parity-r1-v1"},
    {151U, 152U, device::ArchMask::sm121, "cuda-sm121-gdn-convolution-parity-r1-v1"},
    {152U, 153U, device::ArchMask::sm89, "cuda-sm89-gdn-recurrence-parity-r1-v1"},
    {152U, 153U, device::ArchMask::sm121, "cuda-sm121-gdn-recurrence-parity-r1-v1"},
    {153U, 154U, device::ArchMask::sm89, "cuda-sm89-attention-decode-bf16-scores-r1-v1"},
    {153U, 154U, device::ArchMask::sm121, "cuda-sm121-attention-decode-bf16-scores-r1-v1"},
    {154U, 155U, device::ArchMask::sm89, "cuda-sm89-attention-decode-bf16-values-r1-v1"},
    {154U, 155U, device::ArchMask::sm121, "cuda-sm121-attention-decode-bf16-values-r1-v1"},
    {155U, 156U, device::ArchMask::sm89, "cuda-sm89-attention-decode-bf16-combine-r1-v1"},
    {155U, 156U, device::ArchMask::sm121, "cuda-sm121-attention-decode-bf16-combine-r1-v1"},
    {156U, 157U, device::ArchMask::sm89, "cuda-sm89-packed-nvfp4-gate-up-r1-k8-pipe-v1"},
    {156U, 157U, device::ArchMask::sm121, "cuda-sm121-packed-nvfp4-gate-up-r1-k8-pipe-v1"},
    {157U, 158U, device::ArchMask::sm89, "cuda-sm89-packed-mxfp8-gate-up-r1-k8-pipe-v1"},
    {157U, 158U, device::ArchMask::sm121, "cuda-sm121-packed-mxfp8-gate-up-r1-k8-pipe-v1"},
    {158U, 159U, device::ArchMask::sm89, "cuda-sm89-packed-nvfp4-down-combine-r1-k8-pipe-v1"},
    {158U, 159U, device::ArchMask::sm121, "cuda-sm121-packed-nvfp4-down-combine-r1-k8-pipe-v1"},
    {159U, 160U, device::ArchMask::sm89, "cuda-sm89-packed-mxfp8-down-combine-r1-k8-pipe-v1"},
    {159U, 160U, device::ArchMask::sm121, "cuda-sm121-packed-mxfp8-down-combine-r1-k8-pipe-v1"},
    {160U, 161U, device::ArchMask::sm121, "cuda-sm121-packed-nvfp4-down-combine-conv4-residual-r1-k8-pdl-v1"},
    {161U, 162U, device::ArchMask::sm121, "cuda-sm121-packed-mxfp8-down-combine-conv4-residual-r1-k8-pdl-v1"},
    {162U, 166U, device::ArchMask::sm89, "cuda-sm89-tall-bf16-three-term-v1"},
    {162U, 166U, device::ArchMask::sm121, "cuda-sm121-tall-bf16-three-term-v1"},
    {166U, 170U, device::ArchMask::sm89, "cuda-sm89-tall-q8-bf16-group-fold-v1"},
    {166U, 170U, device::ArchMask::sm121, "cuda-sm121-tall-q8-bf16-group-fold-v1"},
    {170U, 174U, device::ArchMask::sm121, "cuda-sm121-tall-nvfp4-expanded-f16-v1"},
    {174U, 178U, device::ArchMask::sm121, "cuda-sm121-tall-nvfp4-expanded-e4m3-v1"},
    {178U, 182U, device::ArchMask::sm121, "cuda-sm121-tall-nvfp4-tile-mma-f32-v1"},
};

constexpr auto cuda_variants = expand_targets<338>(cuda_entries, cuda_targets);
// END D4 INSTANCES

// These are composite serial stages. Their retained typed launcher has already
// resolved arithmetic, format and scratch for the model. Report no costs for a
// stage without per-kernel counts, and use the resident graph's own admission.
#define STRIX_HIP_SERIAL_STAGES(ROW) \
    ROW(token_embedding, gather, "serial.embedding", "src/hip_embedding_launcher.hip") \
    ROW(position_prepare, elementwise, "serial.position", "src/hip_runtime_launchers.hip") \
    ROW(hyper_expand, combine, "serial.hc.expand", "src/hip_runtime_launchers.hip") \
    ROW(ple, inject, "serial.ple", "src/hip_ple_launcher.hip") \
    ROW(attn_hyper_mix, mix, "serial.hc.attn_mix", "src/hip_hyper_mix_launcher.hip") \
    ROW(gated_delta_net, attend, "serial.gdn", "src/hip_gdn_launcher.hip") \
    ROW(indexed_attention, attend, "serial.qsa.indexed", "src/hip_indexed_attention_launcher.hip") \
    ROW(attn_inject, inject, "serial.hc.attn_inject", "src/hip_hyper_mix_launcher.hip") \
    ROW(mlp_hyper_mix, mix, "serial.hc.mlp_mix", "src/hip_hyper_mix_launcher.hip") \
    ROW(moe_route, route, "serial.moe.route", "src/hip_moe_route_launcher.hip") \
    ROW(moe_experts, linear, "serial.moe.experts", "src/hip_moe_experts_launcher.hip") \
    ROW(shared_expert, linear, "serial.moe.shared", "src/hip_shared_expert_launcher.hip") \
    ROW(moe_combine, combine, "serial.moe.combine", "src/hip_runtime_launchers.hip") \
    ROW(mlp_inject, inject, "serial.hc.mlp_inject", "src/hip_hyper_mix_launcher.hip") \
    ROW(final_hyper_mix, mix, "serial.hc.final", "src/hip_hyper_mix_launcher.hip") \
    ROW(lm_head, head, "serial.head", "src/hip_lm_head_launcher.hip")

// A composite stage runs every row of its compiled plan itself (decode r1, known-prefix window rows, the MTP prompt
// prefill), so one launcher serves each rows class: the key names the class, the launcher accepts any width.
#define STRIX_HIP_SERIAL_REF(op, kind, form, file) \
    constexpr LauncherRef hip_serial_##op{form, file, "serial", std::numeric_limits<std::uint32_t>::max()};
STRIX_HIP_SERIAL_STAGES(STRIX_HIP_SERIAL_REF)
#undef STRIX_HIP_SERIAL_REF

// Only gfx1151 is currently qualified for the retained HIP serial stages; other
// HIP targets (gfx942, gfx950, gfx120x, etc.) are intentionally excluded and
// explicitly refused by bind_hip_serial_stage_for_arch until qualified.
constexpr device::ArchMask kQualifiedHipSerialArch = device::ArchMask::gfx1151;

constexpr KernelEntry hip_serial_entries[] = {
#define STRIX_HIP_SERIAL_ENTRY(op, kind, form, file) \
    instance<OperandClass::f32_fma, RowsClass::r1, hip_serial_##op>( \
        graph::Op::kind, form, {"", 0U}, kQualifiedHipSerialArch, form ".hip.v1", false), \
    instance<OperandClass::f32_fma, RowsClass::r2_8, hip_serial_##op>( \
        graph::Op::kind, form, {"", 0U}, kQualifiedHipSerialArch, form ".hip.r2_8.v1", false), \
    instance<OperandClass::f32_fma, RowsClass::r9_32, hip_serial_##op>( \
        graph::Op::kind, form, {"", 0U}, kQualifiedHipSerialArch, form ".hip.r9_32.v1", false), \
    instance<OperandClass::f32_fma, RowsClass::tall, hip_serial_##op>( \
        graph::Op::kind, form, {"", 0U}, kQualifiedHipSerialArch, form ".hip.tall.v1", false),
    STRIX_HIP_SERIAL_STAGES(STRIX_HIP_SERIAL_ENTRY)
#undef STRIX_HIP_SERIAL_ENTRY
};
constexpr auto all_hip_entries = [] {
    std::array<KernelEntry, std::size(hip_entries) + std::size(hip_serial_entries)> all{};
    auto end = std::copy(std::begin(hip_entries), std::end(hip_entries), all.begin());
    std::copy(std::begin(hip_serial_entries), std::end(hip_serial_entries), end);
    return all;
}();

KernelKey hip_serial_key(SerialOp op, std::uint32_t rows) {
    switch (op) {
#define STRIX_HIP_SERIAL_KEY(op_name, kind, form, file) \
    case SerialOp::op_name: return {graph::Op::kind, form, {"", 0U}, OperandClass::f32_fma, rows_class(rows)};
    STRIX_HIP_SERIAL_STAGES(STRIX_HIP_SERIAL_KEY)
#undef STRIX_HIP_SERIAL_KEY
#undef STRIX_HIP_SERIAL_STAGES
    }
    throw std::invalid_argument("unsupported HIP serial operator");
}

const ExecutionLauncher* bind_hip_serial_entry(
    const KernelEntry* entry, std::uint32_t rows, const ExecutionLauncher* launcher) {
    if (!entry || !launcher || rows == 0) return nullptr;
    EntryBinder binder{[](void*, const LauncherRef&, const LaunchSite& site) -> EntryLaunch {
        EntryLaunch bound{};
        bound.serial = static_cast<const ExecutionLauncher*>(site.backend_args);
        return bound;
    }, nullptr};
    LaunchSite site{};
    site.scratch = {};
    site.rows = rows;
    site.backend_args = launcher;
    return entry->bind(site, binder).serial;
}

Catalog make_catalog(Backend backend) {
    Catalog result;
    result.add(Catalog::builtin_entries(backend));
    if (backend == Backend::cuda) result.add(cuda_variants);
    return result;
}

} // namespace

bool KernelKey::operator==(const KernelKey& other) const noexcept { return key_fields(*this) == key_fields(other); }

const ExecutionLauncher* bind_hip_serial_stage_for_arch(
    const ExecutionKernelBinding& step, std::uint32_t rows, const ExecutionLauncher* launcher,
    device::ArchMask arch) {
    if (!launcher || rows == 0 || arch == device::ArchMask::none) return nullptr;
    const KernelKey key = hip_serial_key(step.op, rows);
    const auto entries = Catalog::builtin(Backend::hip).find(key, arch);
    if (entries.empty() || (entries.front()->arch & arch) != arch) return nullptr;
    return bind_hip_serial_entry(entries.front(), rows, launcher);
}

const ExecutionLauncher* bind_hip_serial_stage_for_arch(
    const ExecutionKernelBinding& step, std::uint32_t rows, const ExecutionLauncher* launcher,
    const device::Capabilities& caps) {
    if (!launcher || rows == 0 || caps.hip_arch.empty()) return nullptr;
    const KernelKey key = hip_serial_key(step.op, rows);
    const auto entries = Catalog::builtin(Backend::hip).find(key, caps);
    if (entries.empty()) return nullptr;
    return bind_hip_serial_entry(entries.front(), rows, launcher);
}

const ExecutionLauncher* bind_hip_serial_stage(
    const ExecutionKernelBinding& step, std::uint32_t rows, const ExecutionLauncher* launcher) {
    return bind_hip_serial_stage_for_arch(step, rows, launcher, kQualifiedHipSerialArch);
}

bool Catalog::Less::operator()(const KernelKey& lhs, const KernelKey& rhs) const noexcept {
    return key_fields(lhs) < key_fields(rhs);
}

void Catalog::add(std::span<const KernelEntry> entries) {
    // Stage additions so a failed allocation or validation leaves existing
    // lookups valid. Node merge also preserves successful lookup spans.
    decltype(entries_) added;
    for (const KernelEntry& entry : entries) {
        if (entry.key.form.empty() || entry.arch == device::ArchMask::none || entry.identity.empty() ||
            !entry.cost || !entry.workspace || !entry.bind || !entry.launcher || entry.launcher->symbol.empty() ||
            entry.launcher->source.empty() || entry.launcher->max_rows == 0) {
            throw std::invalid_argument("incomplete kernel entry");
        }
        const auto conflicts = [&](const KernelEntry* other) {
            return (other->arch & entry.arch) != device::ArchMask::none || other->identity == entry.identity;
        };
        auto& pending = added[entry.key];
        const auto prior = entries_.find(entry.key);
        if ((prior != entries_.end() && std::any_of(prior->second.begin(), prior->second.end(), conflicts)) ||
            std::any_of(pending.begin(), pending.end(), conflicts))
            throw std::invalid_argument("duplicate kernel key or overlapping target");
        pending.push_back(&entry);
    }
    entries_.merge(added);
    // Existing keys stay in added. Splicing keeps every returned pointer slot stable.
    for (auto& [key, variants] : added) {
        auto& prior = entries_.find(key)->second;
        prior.splice(prior.end(), variants);
    }
}

std::span<const KernelEntry* const> Catalog::find(const KernelKey& key, device::ArchMask arches) const {
    const auto it = entries_.find(key);
    if (it == entries_.end()) return {};
    for (const auto& row : it->second)
        if ((row->arch & arches) != device::ArchMask::none) return {&row, 1};
    return {};
}

std::span<const KernelEntry* const> Catalog::find(const KernelKey& key, const device::Capabilities& caps) const {
    using device::ArchMask;
    if (!caps.hip_arch.empty()) {
        if (caps.major || caps.minor || caps.module) return {};
        const ArchMask arch = device::arch_mask(caps.hip_arch);
        const auto target = hip::arch::target_from_name(caps.hip_arch);
        // Related RDNA 3.5 members have catalogue masks but no individual tuning row.
        const unsigned expected_wave = target == hip::arch::Target::Unknown &&
                hip::arch::family_from_name(caps.hip_arch) == hip::arch::Family::Rdna35
            ? 32U : hip::arch::caps(target).wave_size;
        if (arch == ArchMask::none || !expected_wave || caps.wave_size != expected_wave)
            return {};
        return find(key, arch);
    }
    ArchMask arch = ArchMask::none;
    if (caps.major == 8 && caps.minor == 9) arch = ArchMask::sm89;
    if (caps.major == 10 && caps.minor == 0) arch = ArchMask::sm100;
    if (caps.major == 10 && caps.minor == 3) arch = ArchMask::sm103;
    if (caps.major == 12 && caps.minor == 0) arch = ArchMask::sm120;
    if (caps.major == 12 && caps.minor == 1) arch = ArchMask::sm121;
    if (caps.major == 13 && caps.minor == 0) arch = ArchMask::sm130;
    const auto found = find(key, arch);
    if (found.empty() || !caps.module) return found;
    const auto feature = found.front()->launcher->feature;
    if (!caps.module->supports(caps.major, caps.minor, feature) ||
        (feature == cuda::arch::Feature::pdl && !caps.pdl)) return {};
    return found;
}

std::span<const KernelEntry> Catalog::builtin_entries(Backend backend) noexcept {
    switch (backend) {
    case Backend::cuda: return cuda_entries;
    case Backend::hip: return all_hip_entries;
    case Backend::cpu:
    case Backend::sycl: return {};
    }
    return {};
}

const Catalog& Catalog::builtin(Backend backend) {
    switch (backend) {
    case Backend::cuda: {
        static const Catalog cuda = make_catalog(Backend::cuda);
        return cuda;
    }
    case Backend::hip: {
        static const Catalog hip = make_catalog(Backend::hip);
        return hip;
    }
    case Backend::cpu:
    case Backend::sycl: {
        static const Catalog empty;
        return empty;
    }
    }
    throw std::invalid_argument("unknown catalogue backend");
}

double operand_peak_tops(OperandClass act, const device::Peaks& peaks, bool dp4a_from_fp32) noexcept {
    switch (act) {
    case OperandClass::f32_fma: return peaks.fp32;
    case OperandClass::f16_mma:
    case OperandClass::f16_hilo: return peaks.fp16;
    case OperandClass::bf16_mma: return peaks.bf16;
    case OperandClass::fp8_mma: return peaks.fp8;
    case OperandClass::fp4_mma: return peaks.fp4;
    case OperandClass::a8_imma: return peaks.int8;
    case OperandClass::a4_imma:
        if (peaks.int4 > 0.0) return peaks.int4;
        if (peaks.fp4 > 0.0) return peaks.fp4;
        return peaks.int8 > 0.0 ? 2.0 * peaks.int8 : 0.0;
    case OperandClass::i8_dp4a:
        return (dp4a_from_fp32 && peaks.fp32 > 0.0) ? 4.0 * peaks.fp32 : 0.0;
    }
    return 0.0;
}

EntryCost calibrated_cost(const KernelEntry& entry, const LaunchSite& site, const device::Profile& profile,
                          const CostCalibration& calibration) noexcept {
    EntryCost raw = entry.cost ? entry.cost(site, profile)
                               : EntryCost{std::numeric_limits<double>::infinity(), site.weight_bytes,
                                           site.state_bytes, site.macs, site.launches, site.bytes_written};
    const std::uint32_t launches = raw.launches > 0U ? raw.launches : (site.launches > 0U ? site.launches : 1U);
    const std::uint64_t bytes_written = std::max(raw.bytes_written, site.bytes_written);
    raw.launches = launches;
    raw.bytes_written = bytes_written;

    const double launch_us = sanitize_overhead_us(calibration.launch_overhead_us) * static_cast<double>(launches);
    const double bw_eff = sanitize_efficiency(calibration.bandwidth_efficiency);
    const double comp_eff = sanitize_efficiency(calibration.compute_efficiency);
    const double total_bytes = static_cast<double>(raw.weight_bytes) + static_cast<double>(raw.state_bytes) +
                               static_cast<double>(bytes_written);
    const double cal_mem = roof_time(total_bytes, profile.memory_gbytes_ps * bw_eff, 1e3);
    const double peak = operand_peak_tops(entry.key.act, profile.peaks, calibration.price_dp4a_from_fp32);
    const double cal_comp = roof_time(2.0 * static_cast<double>(raw.macs), peak * comp_eff, 1e6);

    if (!std::isfinite(raw.us)) {
        if (!calibration.price_unpriced_fallback) return raw;
        const double body = std::max(cal_mem, cal_comp);
        raw.us = std::isfinite(body) ? (body + launch_us) : std::numeric_limits<double>::infinity();
        return raw;
    }

    // Detect whether entry.cost returned the pure uncalibrated roofline estimate.
    // If so, re-evaluate with bytes_written and BW/compute efficiency; otherwise preserve custom entry timing.
    const double raw_bytes = static_cast<double>(raw.weight_bytes) + static_cast<double>(raw.state_bytes);
    const double uncal_mem = roof_time(raw_bytes, profile.memory_gbytes_ps, 1e3);
    const double uncal_comp =
        roof_time(2.0 * static_cast<double>(raw.macs), operand_peak_tops(entry.key.act, profile.peaks, false), 1e6);
    const double uncal_roof = std::max(uncal_mem, uncal_comp);
    if (raw.us == uncal_roof) {
        const double body = std::max(cal_mem, cal_comp);
        raw.us = std::isfinite(body) ? (body + launch_us) : std::numeric_limits<double>::infinity();
    } else {
        raw.us += launch_us;
    }
    return raw;
}

device::Profile default_arch_profile(device::ArchMask arch) noexcept {
    using device::ArchMask;
    device::Profile p{};
    const auto bits = static_cast<std::uint32_t>(arch);
    const auto only = [&](ArchMask allowed) noexcept {
        return bits != 0U && (bits & ~static_cast<std::uint32_t>(allowed)) == 0U;
    };
    if (only(ArchMask::gfx1151)) {
        // Measured Strix Halo (gfx1151) incumbent profile (data/devices/profiles.toml).
        p.arch = "gfx1151";
        p.memory_gbytes_ps = 243.0;
        p.peaks = {.fp32 = 29.7, .fp16 = 59.4, .bf16 = 59.4, .fp8 = 0.0, .fp4 = 0.0, .int8 = 59.4, .int4 = 118.8};
        p.units = hip::arch::kGfx1151.compute_units;
        p.unit_kind = "CU";
        p.unified = true;
        p.measured = "memory_gbytes_ps,units";
        p.unmeasured = false;
    } else if (only(ArchMask::gfx1150 | ArchMask::gfx1151 | ArchMask::gfx1152 | ArchMask::gfx1153)) {
        // Unmeasured RDNA 3.5 sibling planning baseline (derived from gfx1151 reference).
        p.memory_gbytes_ps = 243.0;
        p.peaks = {.fp32 = 29.7, .fp16 = 59.4, .bf16 = 59.4, .fp8 = 0.0, .fp4 = 0.0, .int8 = 59.4, .int4 = 118.8};
        p.units = 40U;
        p.unit_kind = "CU";
        p.unified = true;
        p.unmeasured = true;
        p.note = "unmeasured RDNA 3.5 sibling planning baseline; only gfx1151 is measured";
    } else if (only(ArchMask::gfx1200 | ArchMask::gfx1201)) {
        // Unmeasured RDNA 4 public-spec planning baseline (RX 9070 XT / gfx1201 reference).
        p.arch = arch == ArchMask::gfx1200 ? "gfx1200" : "gfx1201";
        p.memory_gbytes_ps = 640.0;
        p.peaks = {.fp32 = 48.7, .fp16 = 195.0, .bf16 = 195.0, .fp8 = 389.0, .fp4 = 0.0, .int8 = 389.0};
        p.units = arch == ArchMask::gfx1200 ? hip::arch::kGfx1200.compute_units : hip::arch::kGfx1201.compute_units;
        p.unit_kind = "CU";
        p.unmeasured = true;
        p.note = "unmeasured RDNA 4 public-spec planning baseline";
    } else if (only(ArchMask::gfx942)) {
        // Unmeasured CDNA 3 (gfx942 / MI300X) public-spec planning baseline; no native FP4 MFMA.
        p.arch = "gfx942";
        p.memory_gbytes_ps = 5300.0;
        p.peaks = {.fp32 = 163.4, .fp16 = 1307.0, .bf16 = 1307.0, .fp8 = 2614.0, .fp4 = 0.0, .int8 = 2614.0};
        p.units = hip::arch::kGfx942.compute_units;
        p.unit_kind = "CU";
        p.unmeasured = true;
        p.note = "unmeasured CDNA3 (gfx942 / MI300X) public-spec planning baseline; no native FP4";
    } else if (only(ArchMask::gfx950)) {
        // Unmeasured CDNA 4 (gfx950 / MI350X) public-spec planning baseline (256 CUs, HBM3E, native FP4 MFMA).
        p.arch = "gfx950";
        p.memory_gbytes_ps = 8000.0;
        p.peaks = {.fp32 = 144.2, .fp16 = 2309.0, .bf16 = 2309.0, .fp8 = 4614.0, .fp4 = 9228.0, .int8 = 4614.0};
        p.units = hip::arch::kGfx950.compute_units;
        p.unit_kind = "CU";
        p.unmeasured = true;
        p.note = "unmeasured CDNA4 (gfx950 / MI350X) public-spec planning baseline; requires target measurement";
    } else if (only(ArchMask::sm89)) {
        // Unmeasured Ada (sm_89 / RTX 4090) public-spec planning baseline.
        p.arch = "sm_89";
        p.memory_gbytes_ps = 1008.0;
        p.peaks = {.fp32 = 82.6, .fp16 = 330.3, .bf16 = 165.2, .fp8 = 660.6, .fp4 = 0.0, .int8 = 660.6};
        p.units = 128U;
        p.unit_kind = "SM";
        p.unmeasured = true;
        p.note = "unmeasured Ada (sm_89 / RTX 4090) public-spec planning baseline";
    } else if (only(ArchMask::sm120)) {
        // Blackwell (sm_120 / RTX PRO 6000) planning baseline (data/devices/profiles.toml).
        p.arch = "sm_120";
        p.memory_gbytes_ps = 1792.0;
        p.peaks = {.fp32 = 125.0, .fp16 = 500.0, .bf16 = 500.0, .fp8 = 1000.0, .fp4 = 2000.0, .int8 = 1000.0};
        p.units = 188U;
        p.unit_kind = "SM";
        p.measured = "units";
        p.unmeasured = false;
    } else if (only(ArchMask::sm121)) {
        // Unmeasured GB10 (sm_121 / DGX Spark) public-spec planning baseline.
        p.arch = "sm_121";
        p.memory_gbytes_ps = 273.0;
        p.peaks = {.fp32 = 31.25, .fp16 = 125.0, .bf16 = 125.0, .fp8 = 250.0, .fp4 = 500.0, .int8 = 250.0};
        p.units = 48U;
        p.unit_kind = "SM";
        p.unified = true;
        p.unmeasured = true;
        p.note = "unmeasured GB10 (sm_121) public-spec planning baseline";
    } else {
        // Conservative unqualified fallback for unknown, unprofiled (e.g. sm_100/sm_103/sm_130),
        // or ambiguous multi-architecture masks: report zero rates so roofline costing stays
        // unpriced (+inf) rather than assuming Blackwell-class hardware.
        p.memory_gbytes_ps = 0.0;
        p.peaks = {};
        p.units = 0U;
        p.unified = false;
        p.unmeasured = true;
        p.note = "unqualified or unknown architecture; supply an explicit device::Profile";
    }
    return p;
}

} // namespace strix::exec
