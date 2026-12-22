#pragma once

#include "glm/load/glm_rank_defaults.hpp"
#include "strix/device/hip_gate.hpp"
#include "strix/dist/link_layout.hpp"
#include "strix/route_receipt.hpp"

#include <algorithm>
#include <cstdio>
#include <string_view>

namespace strix::glm::rank_defaults {

// This receipt used one integrated 8060S per rank, the host transport, and two
// streams per 40 Gb/s cable. Unknown/mixed bindings decline in the pair vote.
// The runtime spells the product with or without the vendor prefix ("AMD Radeon 8060S Graphics" on one ROCm,
// "Radeon 8060S Graphics" on the nodes' default one): both name the same integrated gfx1151 device.
inline bool measured_prefill_device_name(std::string_view name) {
    if (name.starts_with("AMD ")) name.remove_prefix(4);
    return name == "Radeon 8060S Graphics";
}
// The link layout is shared data (strix::dist::LinkLayout / OpenedTransport::link_layout): only layouts listed in kMeasuredPrefillLayouts admit
// the measured execution; prefill_link() spells the run's layout for the execution key.
inline bool measured_prefill_pair(const strix::device::Visible& device, const strix::dist::LinkLayout& layout) {
    if (device.vendor != strix::device::Vendor::amd || !device.integrated || device.arch != "gfx1151" ||
        !measured_prefill_device_name(device.name)) return false;
    return strix::dist::measured_layout(layout, kMeasuredPrefillLayouts);
}
inline bool measured_prefill_pair(const strix::device::Visible& device, const auto& streams, bool direct) {
    return measured_prefill_pair(device, strix::dist::classify_link(streams, direct));
}
// The run's layout key when it is a measured layout, else the first (literal-row) layout: a declined pair never
// spells an execution, so the key only matters for admitted runs.
inline std::string_view prefill_link(const strix::dist::LinkLayout& layout) {
    const auto key = layout.key();
    for (const auto measured : kMeasuredPrefillLayouts)
        if (measured == key) return measured;
    return kMeasuredPrefillLayouts[0];
}
inline std::string_view prefill_link(const auto& streams, bool direct) {
    return prefill_link(strix::dist::classify_link(streams, direct));
}

// The architecture this process bound names the startup scope of the pair rows (pf_wire_bf16, Request::startup_device).
// Without a binding the request is left as scanned and resolves for the measured pair device.
inline Request with_bound_device(Request request) {
    if (const auto* bound = strix::device::hip_bound()) request.startup_device = bound->visible.arch;
    return request;
}

inline bool measured_prefill_pair(const strix::dist::LinkLayout& layout) {
    const auto* bound = strix::device::hip_bound();
    return bound && measured_prefill_pair(bound->visible, layout);
}
inline bool measured_prefill_pair(const auto& streams, bool direct) {
    return measured_prefill_pair(strix::dist::classify_link(streams, direct));
}

// Pipelined (2-stage), replicated KV, full query chunks. The scratch storage (routed or full arena) is not an
// arithmetic choice; it is spelled in the execution key instead (PrefillWork::routed_scratch).
inline bool measured_prefill_layout(unsigned pipeline) {
    const auto& layout = strix::glm::pf::capacity_layout();
    return pipeline == 2 && !layout.sharded && layout.query_window == 0;
}
inline bool routed_prefill_scratch() { return strix::glm::pf::capacity_layout().routed; }

// Per-prompt receipt of the pf_wmma ladder decision (FAST band row / TURBO rows). When the prompt reached the ladder
// (voted pair, ordinary workload), the second line is the shared strix-ladder/v1 route of that prompt's regime: it
// names the deciding row (or why none applies).
inline void report_prefill_wmma(unsigned rank, const Request& r, const Effective& e, const EnvGet& env,
                                const PrefillWork& work, bool selected, std::string_view raw_link = {}) {
    const char* profile = r.product.profile ? strix::profile::name(*r.product.profile) : "default";
    auto keyed_work = work;
    if (e.mtp_spec.value == "0" && e.mtp.value == "0" && e.spec.value == "0") keyed_work.mtp = false;
    const auto product = work.pair_ready && ordinary_lossy_prefill(r, e)
        ? resolve_product(r, env, e.baseline, keyed_work) : std::nullopt;
    const auto* row = product ? product->find("pf_wmma") : nullptr;
    // The first unmet condition of select_prefill_wmma, in its order (the pair_ready vote folds device, link, layout
    // and the whole-prompt route of the entry point).
    const bool unmeasured_link = !raw_link.empty() &&
        std::none_of(std::begin(kMeasuredPrefillLayouts), std::end(kMeasuredPrefillLayouts),
                     [&](std::string_view m) { return m == raw_link; });
    const bool explicit_off = env_is(env, "STRIX_GLM_PF_WMMA", "0");
    const char* why = selected && row && row->status == strix::profile::Status::explicit_env
        ? "explicit opt-in; wider qualification not implied"
        : selected && row && row->status == strix::profile::Status::unqualified
        ? "unqualified benchmark opt-in (--allow-pending)"
        : selected ? "matched 8060S TP2 ladder row"
        : explicit_off ? "disabled (STRIX_GLM_PF_WMMA=0)"
        : !work.pair_ready && work.prompt > kPrefillBandMaxPrompt ? "outside measured execution: prompt above the FAST band"
        : !work.pair_ready && unmeasured_link ? "outside measured execution: unmeasured link layout"
        : !work.pair_ready ? "outside measured execution: pair device / link / layout / prompt route"
        : !ordinary_lossy_prefill(r, e)
            ? (e.mtp_spec.value == "0"
                   ? "outside measured execution: mtp-spec=0 (mixed or non-plain MTP state)"
                   : "outside measured execution: not the ordinary pair workload")
        : !measured_prefill_switches(e, env) ? "outside measured execution: prefill composition"
        : work.rows != kTurboPrefillRows ? "outside measured execution: chunk"
        : work.lanes != 1 ? "outside measured execution: lanes" : "no ladder row applies";
    std::fprintf(stderr, "rank %u glm-pf-wmma-x profile=%s prompt=%llu chunk=%u lanes=%u scratch=%s effective=%s (%s)\n",
                 rank, profile, static_cast<unsigned long long>(work.prompt), work.rows, work.lanes,
                 work.routed_scratch ? "routed" : "full", selected ? "wmma" : "exact-cores", why);
    const char* raw_req = env("STRIX_GLM_PF_WMMA");
    const std::string_view requested = raw_req != nullptr && *raw_req != 0 ? raw_req : "default";
    const strix::route::Reason receipt_reason = selected ? strix::route::Reason::selected
        : explicit_off ? strix::route::Reason::disabled
        : !work.pair_ready || !ordinary_lossy_prefill(r, e) || !measured_prefill_switches(e, env)
            ? strix::route::Reason::wrong_route
        : work.rows != kTurboPrefillRows || work.lanes != 1 ? strix::route::Reason::shape
        : strix::route::Reason::no_match;
    // Keep startup glm.pf_wmma (and the pair-hello numerical fingerprint) immutable; record the last evaluated
    // prompt's full WMMA bundle decision as a separate non-numeric receipt lever.
    strix::route::lever("glm.pf_wmma_prompt", requested, selected ? "f16_wmma" : "exact", receipt_reason, false,
                        std::string("last evaluated prompt full WMMA bundle: ") + why);
    const bool lossy_profile = r.product.profile == strix::profile::Name::fast ||
                               r.product.profile == strix::profile::Name::turbo;
    const bool unexpected_fallback = !selected && lossy_profile && !e.baseline &&
        (!ordinary_lossy_prefill(r, e) || !work.pair_ready) && work.prompt <= kPrefillBandMaxPrompt &&
        !env_is(env, "STRIX_GLM_PF_WMMA", "0");
    if (unexpected_fallback) {
        const std::string link_label = !raw_link.empty() ? std::string(raw_link) : std::string(work.link);
        std::fprintf(stderr,
                     "WARNING: rank %u %s prefill fell back to exact-cores (WMMA bundle inactive): %s "
                     "[link=%s prompt=%llu chunk=%u lanes=%u wire=%s]\n",
                     rank, profile, why, link_label.c_str(), static_cast<unsigned long long>(work.prompt),
                     work.rows, work.lanes,
                     e.wire_int8_on ? "int8" : e.wire_bf16_on ? "bf16" : "fp32");
    }
    if (!work.pair_ready || !ordinary_lossy_prefill(r, e)) return;
    if (row != nullptr && !row->ladder.empty()) std::fprintf(stderr, "rank %u %s\n", rank, row->ladder.c_str());
    // The promotion key this prompt ran under (tools/strix-gate/promote.py drafts the manifest entry from it).
    if (product && !work.scope.pack_sha256.empty()) std::fprintf(stderr, "profile %s\n", product->json().c_str());
}

}  // namespace strix::glm::rank_defaults
