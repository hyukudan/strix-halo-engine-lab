#include "strix/exec/lowering.hpp"

#include "strix/env_flags.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>
#include <tuple>
#include <utility>

namespace strix::exec {
namespace {

using graph::Format;
using graph::Op;

constexpr std::pair<std::string_view, Op> op_names[] = {
    {"linear", Op::linear}, {"attend", Op::attend}, {"select", Op::select}, {"route", Op::route},
    {"combine", Op::combine}, {"norm", Op::norm}, {"mix", Op::mix}, {"inject", Op::inject}, {"head", Op::head},
    {"elementwise", Op::elementwise}, {"store", Op::store}, {"copy", Op::copy}, {"clear", Op::clear},
    {"upload", Op::upload}, {"download", Op::download}, {"gather", Op::gather}, {"argmax", Op::argmax}};

std::string_view op_name(Op op) noexcept {
    for (const auto& [name, value] : op_names) if (value == op) return name;
    return "?";
}

std::string_view format_name(Format f) noexcept {
    switch (f) {
    case Format::none: return "none";
    case Format::f32: return "f32";
    case Format::f16: return "f16";
    case Format::bf16: return "bf16";
    case Format::q8_0: return "q8_0";
    case Format::q4_k: return "q4_k";
    case Format::q6_k: return "q6_k";
    case Format::iu4: return "iu4";
    case Format::nvfp4: return "nvfp4";
    case Format::mxfp8: return "mxfp8";
    case Format::int4_g128: return "int4_g128";
    default: break;
    }
    return "?";
}

bool native(Op op) noexcept { return op == Op::copy || op == Op::clear || op == Op::upload || op == Op::download; }

// HIP rows spelled differently from the declaration key. The R1 microscaled down projection writes the weighted
// expert merge in the same call, so its catalogue row is the combine; weightless declarations of norm / mix forms
// whose row carries its gain format name that format.
constexpr LowerRule hip_rules[] = {
    {Op::linear, "microscaled.packed_down_combine.k8", Format::nvfp4, Op::combine,
     "microscaled.packed_down_combine.k8", {"nvidia.nvfp4", 1U}},
    {Op::linear, "microscaled.packed_down_combine.k8", Format::mxfp8, Op::combine,
     "microscaled.packed_down_combine.k8", {"block.mxfp8.e4m3-e8m0.g32", 1U}},
    {Op::norm, "rms", Format::none, Op::norm, "norm.rms.bf16_store", {"plain.bf16", 1U}},
    {Op::mix, "residual_bank", Format::none, Op::mix, "residual_bank", {"plain.f32", 1U}},
    {Op::linear, "", Format::bf16, Op::linear, "rows.fma_bf16", {"plain.bf16", 1U}},
    {Op::linear, "", Format::f32, Op::linear, "rows.column", {"plain.f32", 1U}},
    {Op::linear, "", Format::q8_0, Op::linear, "rows", {"gguf.q8_0", 1U}},
    {Op::gather, "", Format::bf16, Op::gather, "embedding", {"plain.bf16", 1U}},
    {Op::argmax, "", Format::none, Op::argmax, "greedy", {"", 0U}},
};

// CUDA rows spelled differently from the declaration key, backed by existing entries in the builtin CUDA catalogue.
constexpr LowerRule cuda_rules[] = {
    {Op::linear, "microscaled.packed_down_combine.k8", Format::nvfp4, Op::combine,
     "microscaled.packed_down_combine.k8", {"nvidia.nvfp4", 1U}},
    {Op::linear, "microscaled.packed_down_combine.k8", Format::mxfp8, Op::combine,
     "microscaled.packed_down_combine.k8", {"block.mxfp8.e4m3-e8m0.g32", 1U}},
    {Op::norm, "rms", Format::none, Op::norm, "norm.rms.bf16_store", {"plain.bf16", 1U}},
    {Op::norm, "rms", Format::bf16, Op::norm, "norm.rms.bf16_store", {"plain.bf16", 1U}},
    {Op::norm, "rms", Format::f32, Op::norm, "norm.rms", {"plain.f32", 1U}},
    {Op::norm, "message_rms", Format::none, Op::norm, "residual.bank", {"", 0U}},
    {Op::mix, "residual_bank", Format::none, Op::mix, "residual.bank", {"", 0U}},
    {Op::mix, "residual_bank", Format::f32, Op::mix, "residual.bank", {"", 0U}},
    {Op::mix, "message_bank", Format::none, Op::combine, "residual.controller", {"", 0U}},
    {Op::combine, "residual.add_mix", Format::none, Op::combine, "residual.add.out_of_place", {"", 0U}},
    {Op::linear, "", Format::bf16, Op::linear, "rows", {"plain.bf16", 1U}},
    {Op::linear, "", Format::f32, Op::linear, "rows", {"plain.f32", 1U}},
    {Op::linear, "", Format::q8_0, Op::linear, "rows", {"gguf.q8_0", 1U}},
    {Op::gather, "", Format::bf16, Op::gather, "embedding.bf16_to_f32", {"plain.bf16", 1U}},
    {Op::gather, "", Format::q8_0, Op::gather, "embedding.q8_to_f32", {"gguf.q8_0", 1U}},
    {Op::head, "head.bf16_softcap", Format::bf16, Op::linear, "r1.bf16_image.fp32_softcap", {"plain.bf16", 1U}},
    {Op::argmax, "", Format::none, Op::argmax, "greedy.final", {"", 0U}},
};

struct Target {
    Op op;
    FormId form;
    weight::FormatId weight;
};

Target target(Backend backend, Op op, std::string_view form, Format format) {
    for (const auto& r : lowering_rules(backend))
        if (r.op == op && r.form == form && r.format == format) return {r.catalogue_op, r.catalogue_form, r.weight};
    return {op, form, format_id(format)};
}

constexpr std::uint32_t representative_rows(RowsClass rows) noexcept {
    switch (rows) {
    case RowsClass::r1: return 1U;
    case RowsClass::r2_8: return 4U;
    case RowsClass::r9_32: return 16U;
    case RowsClass::tall: return 64U;
    }
    return 1U;
}

constexpr std::uint64_t format_bits_per_element(Format f) noexcept {
    switch (f) {
    case Format::f32: return 32U;
    case Format::f16:
    case Format::bf16: return 16U;
    case Format::q8_0:
    case Format::mxfp8: return 8U;
    case Format::q6_k: return 7U;
    case Format::q4_k:
    case Format::iu4:
    case Format::nvfp4:
    case Format::int4_g128: return 4U;
    case Format::none:
    default: return 0U;
    }
}

bool has_workload_counts(const LaunchSite& site) noexcept {
    return site.macs > 0U || site.weight_bytes > 0U || site.state_bytes > 0U || site.bytes_written > 0U;
}

bool has_profile_rates(const device::Profile& profile) noexcept {
    return profile.memory_gbytes_ps > 0.0 || profile.peaks.fp32 > 0.0 || profile.peaks.fp16 > 0.0 ||
           profile.peaks.bf16 > 0.0 || profile.peaks.fp8 > 0.0 || profile.peaks.fp4 > 0.0 ||
           profile.peaks.int8 > 0.0 || profile.peaks.int4 > 0.0;
}

LaunchSite default_launch_site(RowsClass rows, const graph::StageDecl* stage, Format format) noexcept {
    LaunchSite site{};
    site.rows = representative_rows(rows);
    if (stage && stage->operand.rows > 0 && stage->operand.cols > 0) {
        const auto elements =
            static_cast<std::uint64_t>(stage->operand.rows) * static_cast<std::uint64_t>(stage->operand.cols);
        site.macs = static_cast<std::uint64_t>(site.rows) * elements;
        const auto bits = format_bits_per_element(format);
        if (bits > 0U) site.weight_bytes = (elements * bits + 7U) / 8U;
    }
    return site;
}

EntryCost evaluate_missing_workload_cost(const KernelEntry& entry, const LaunchSite& site,
                                         const device::Profile& profile,
                                         const CostCalibration& calibration) noexcept {
    EntryCost raw = entry.cost ? entry.cost(site, profile)
                               : EntryCost{std::numeric_limits<double>::infinity(), site.weight_bytes,
                                           site.state_bytes, site.macs, site.launches, site.bytes_written};
    const std::uint32_t launches = raw.launches > 0U ? raw.launches : (site.launches > 0U ? site.launches : 1U);
    raw.launches = launches;
    raw.bytes_written = std::max(raw.bytes_written, site.bytes_written);
    // Preserve explicit positive custom costs; treat zero-work roofline estimates (0.0 us)
    // and +inf entries uniformly as unpriced so missing workload counts never fabricate a winner.
    if (std::isfinite(raw.us) && raw.us > 0.0) {
        const double overhead_us =
            (std::isfinite(calibration.launch_overhead_us) && calibration.launch_overhead_us > 0.0)
                ? calibration.launch_overhead_us * static_cast<double>(launches)
                : 0.0;
        raw.us += overhead_us;
        return raw;
    }
    raw.us = std::numeric_limits<double>::infinity();
    return raw;
}

double normalized_cost_us(double us) noexcept {
    return std::isnan(us) ? std::numeric_limits<double>::infinity() : us;
}

bool better_candidate(const KernelEntry* cand, const EntryCost& cand_cost, double cand_peak,
                      const KernelEntry* best, const EntryCost& best_cost, double best_peak,
                      bool allow_bit_changing) noexcept {
    if (!best) return true;
    if (!allow_bit_changing && cand->exact != best->exact)
        return cand->exact == lever::Exactness::bitwise;
    const double c_us = normalized_cost_us(cand_cost.us);
    const double b_us = normalized_cost_us(best_cost.us);
    if (c_us != b_us) return c_us < b_us;
    if (cand_cost.launches > 0 && best_cost.launches > 0 && cand_cost.launches != best_cost.launches)
        return cand_cost.launches < best_cost.launches;
    // When total roofline time ties (e.g. both memory-bound at the same weight footprint or both unpriced),
    // prefer higher operand compute throughput, then graph-capturable kernels over graph-breaking ones.
    if (cand_peak != best_peak) return cand_peak > best_peak;
    if (cand->capturable != best->capturable) return cand->capturable;
    return false; // deterministic tie-break: keep earlier canonical operand class
}

const KernelEntry* find(Backend backend, device::ArchMask arch, const Target& t, RowsClass rows,
                        const graph::StageDecl& stage, Format format, LowerOptions options, KernelKey& key) {
    return select_kernel(Catalog::builtin(backend), arch, t.op, t.form, t.weight, rows, key,
                         default_launch_site(rows, &stage, format), options);
}

} // namespace

std::span<const LowerRule> lowering_rules(Backend backend) noexcept {
    if (backend == Backend::hip) return hip_rules;
    if (backend == Backend::cuda) return cuda_rules;
    return {};
}

weight::FormatId format_id(Format f) noexcept {
    switch (f) {
    case Format::none: return {"", 0U};
    case Format::f32: return {"plain.f32", 1U};
    case Format::f16: return {"plain.f16", 1U};
    case Format::bf16: return {"plain.bf16", 1U};
    case Format::q8_0: return {"gguf.q8_0", 1U};
    case Format::q4_k: return {"gguf.q4_k", 1U};
    case Format::q6_k: return {"gguf.q6_k", 1U};
    case Format::iu4: return {"gguf.iu4_g64.strix", 1U};
    case Format::nvfp4: return {"nvidia.nvfp4", 1U};
    case Format::mxfp8: return {"block.mxfp8.e4m3-e8m0.g32", 1U};
    case Format::int4_g128: return {"strix.int4_g128", 1U};
    default: break;
    }
    return {"", 0U};
}

CostCalibration default_cost_calibration() {
    const bool roofline_enabled = envcfg::flag("STRIX_EXEC_COST_ROOFLINE", true, EnvFlagMatch::exact);
    CostCalibration cal{};
    cal.price_unpriced_fallback = roofline_enabled;
    cal.price_dp4a_from_fp32 = roofline_enabled;
    return cal;
}

const KernelEntry* select_kernel(const Catalog& catalog, device::ArchMask arch, graph::Op op, FormId form,
                                 weight::FormatId weight, RowsClass rows, KernelKey& key,
                                 const LaunchSite& site, LowerOptions options) {
    constexpr std::array candidates = {
        OperandClass::f32_fma, OperandClass::bf16_mma, OperandClass::f16_mma, OperandClass::f16_hilo,
        OperandClass::fp8_mma, OperandClass::fp4_mma,  OperandClass::a8_imma, OperandClass::a4_imma,
        OperandClass::i8_dp4a};
    const device::Profile fallback_profile = default_arch_profile(arch);
    const device::Profile& profile = options.profile ? *options.profile : fallback_profile;
    const CostCalibration calibration = options.calibration ? *options.calibration : default_cost_calibration();
    LaunchSite eval_site = site;
    if (eval_site.rows == 0U) eval_site.rows = representative_rows(rows);
    const bool has_counts = has_workload_counts(eval_site);
    const bool has_rates = has_profile_rates(profile);

    const KernelEntry* best = nullptr;
    KernelKey best_key{op, form, weight, OperandClass::f32_fma, rows};
    EntryCost best_cost{std::numeric_limits<double>::infinity(), 0U, 0U, 0U, 0U};
    double best_peak = 0.0;

    for (const auto act : candidates) {
        const KernelKey cand_key{op, form, weight, act, rows};
        const auto found = catalog.find(cand_key, arch);
        if (found.empty()) continue;
        const KernelEntry* cand = found.front();
        const EntryCost cand_cost = has_counts
            ? calibrated_cost(*cand, eval_site, profile, calibration)
            : evaluate_missing_workload_cost(*cand, eval_site, profile, calibration);
        const bool use_peak_tiebreak =
            has_counts || options.missing_cost_policy == MissingCostPolicy::prefer_qualified_incumbent;
        const double cand_peak =
            use_peak_tiebreak ? operand_peak_tops(act, profile.peaks, calibration.price_dp4a_from_fp32) : 0.0;
        if (better_candidate(cand, cand_cost, cand_peak, best, best_cost, best_peak, options.allow_bit_changing)) {
            best = cand;
            best_key = cand_key;
            best_cost = cand_cost;
            best_peak = cand_peak;
        }
    }
    if (options.fallback_reason) {
        SelectionFallbackReason reason = SelectionFallbackReason::none;
        if (best) {
            if (!has_counts && !has_rates) reason = SelectionFallbackReason::missing_workload_and_profile;
            else if (!has_counts) reason = SelectionFallbackReason::missing_workload_counts;
            else if (!has_rates && !std::isfinite(best_cost.us)) reason = SelectionFallbackReason::unmeasured_arch_profile;
            else if (!std::isfinite(best_cost.us)) reason = SelectionFallbackReason::cost_unpriced;
        }
        *options.fallback_reason = reason;
    }
    key = best_key;
    return best;
}

Lowering lower(const graph::ModelDecl& model, Backend backend, device::ArchMask arch, RowsClass rows,
               LowerOptions options) {
    Lowering out;
    for (const auto& g : model.graphs()) {
        std::set<std::pair<const graph::StageDecl*, Format>> seen;
        std::vector<std::uint32_t> slots{0U};
        if (g.stages.select_after) slots.push_back(g.stages.select_after);
        if (g.stages.group) slots.push_back(g.stages.group - 1U);
        for (const auto slot : slots) {
            for (const auto& instance : graph::instances(g.stages, slot)) {
                const auto& s = *instance.decl;
                if (!seen.emplace(&s, instance.format).second) continue;
                LoweredStage row;
                row.graph = g.id;
                row.stage = std::string(s.id);
                row.layer = instance.layer;
                row.op = s.op;
                row.form = std::string(s.entry.empty() ? s.form : s.entry);
                row.format = instance.format;
                if (native(s.op)) {
                    row.kind = LowerKind::native;
                } else if (s.kernels == 0U) {
                    row.kind = LowerKind::fused;
                } else {
                    LowerOptions stage_opts = options;
                    stage_opts.fallback_reason = &row.fallback_reason;
                    row.entry = find(backend, arch, target(backend, s.op, row.form, row.format), rows, s, row.format, stage_opts, row.key);
                    if (!row.entry)
                        out.missing.push_back(g.id + "/" + row.stage + " " + std::string(op_name(s.op)) + ":" + row.form +
                                              "/" + std::string(format_name(row.format)));
                }
                out.stages.push_back(std::move(row));
            }
        }
    }
    return out;
}

} // namespace strix::exec
