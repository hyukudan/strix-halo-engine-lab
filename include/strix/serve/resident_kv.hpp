#pragma once

#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/env_flags.hpp"
#include "strix/kv_storage.hpp"
#include "strix/profile/decline.hpp"

#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>

namespace strix::serve {

// Used by both native bindings before allocating tapes and by the runtime
// itself when admitting the graph or mixed transaction.
[[nodiscard]] inline bool resident_kv_windows_supported(kv::Form form, bool paged, bool host_tail) noexcept {
    if (host_tail) return false;
    if (!paged) return form == kv::Form::bf16;
    static const bool enabled = env_flag_default_on("STRIX_RESIDENT_PAGED_GRAPH");
    return enabled && attn::kv_grouped_rows::supported(form);
}

// Startup admission of the resident KV form per backend, decided before any device allocation.
// CUDA paged quantised KV raised an illegal address in its first replayed DFlash draft/verify graph (RTX ticket
// i30-e3_kvgate: int8 paged128, 64 slots, 2074-row prompt, driver event nvlddmkm 153). The host page geometry of that
// run replays in bounds (kv_form_matrix_tests), so the faulting device access is not yet localised. Until a memcheck
// receipt qualifies the path, the runtime refuses it with a receipt line instead of switching the precision. The
// probe switch admits it only for that qualification run. HIP, linear forms and paged BF16 are unchanged.
enum class ResidentKvDecline : unsigned char { none, cuda_paged_quantized };

[[nodiscard]] constexpr ResidentKvDecline resident_kv_backend_decline(kv::Form form, bool paged, bool cuda,
                                                                     bool probe) noexcept {
    return cuda && paged && form != kv::Form::bf16 && !probe ? ResidentKvDecline::cuda_paged_quantized
                                                             : ResidentKvDecline::none;
}

[[nodiscard]] inline bool cuda_paged_quantized_kv_probe() {
    static const bool enabled = env_flag_default_off("STRIX_CUDA_PAGED_QKV_PROBE");
    return enabled;
}

// A probe must reach chained replay using the canonical paged row-split body.
// In particular, paged INT8 stays outside that graph even with the probe on.
[[nodiscard]] constexpr bool resident_draft_graph_kv_admits(kv::Form form, bool paged, bool cuda,
                                                            bool row_split, bool probe) noexcept {
    return !cuda || form == kv::Form::bf16 ||
           (paged && row_split && probe && attn::kv_grouped_rows::row_split_paged_form(form));
}

[[nodiscard]] inline bool resident_draft_graph_kv_supported(kv::Form form, bool paged, bool host_tail,
                                                            bool cuda, bool row_split) noexcept {
    const bool probe = cuda && paged && row_split && form != kv::Form::bf16 && cuda_paged_quantized_kv_probe();
    return resident_draft_graph_kv_admits(form, paged, cuda, row_split, probe) &&
           resident_kv_windows_supported(form, paged, host_tail);
}

// Returns the form when admitted; otherwise prints the decline receipt and throws before the decoder allocates.
inline kv::Form admit_resident_kv_form(kv::Form form, bool paged, bool cuda) {
    if (resident_kv_backend_decline(form, paged, cuda, false) == ResidentKvDecline::none) return form;
    const bool probe = cuda_paged_quantized_kv_probe();
    const auto name = kv::name(form);
    std::fprintf(stderr, "strix-kv-decline/v1 backend=cuda form=%.*s layout=paged %s reason=unqualified-device-fault "
                         "ticket=i30-e3_kvgate switch=STRIX_CUDA_PAGED_QKV_PROBE\n",
                 static_cast<int>(name.size()), name.data(), probe ? "admitted=probe" : "declined");
    if (probe) return form;
    profile::record_decline({"STRIX_CUDA_PAGED_QKV_PROBE", "kv=" + std::string(name) + " layout=paged", "refused",
                             profile::DeclineOrigin::backend, {},
                             "unqualified CUDA paged quantised KV device fault (ticket i30-e3_kvgate)"},
                            std::cerr);
    throw std::invalid_argument("CUDA paged quantised KV is declined until its device fault is qualified; "
                                "use the BF16 KV or the linear layout");
}

}  // namespace strix::serve
