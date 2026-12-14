#pragma once
#include <cstdint>
#include <span>
#include <memory>
#include <stdexcept>
#include "strix/model_runtime_binding.hpp"

namespace strix {
namespace spec { class MtpSelectorExchange; }
struct MtpQ4SourceIdentity {
    std::shared_ptr<const void> owner;
    std::uint64_t generation=0,elements=0;
    ModelContentIdentity content;
};
inline void require_same_mtp_q4_source(const MtpQ4SourceIdentity& retained,const MtpQ4SourceIdentity& requested) {
    if(!requested.owner || !requested.generation || !requested.content.valid() ||
       retained.owner.get()!=requested.owner.get() || retained.generation!=requested.generation ||
       retained.elements!=requested.elements || retained.content!=requested.content)
        throw std::invalid_argument("MTP Q4 source generation/content/owner changed");
}

// MTP FFN geometry (hidden, intermediate, experts, top-k); the Flash Next sidecar is the canonical one.
struct HipMtpFfnGeometry {std::uint32_t hidden=0,intermediate=0,experts=0,top_k=0;};
inline constexpr HipMtpFfnGeometry hip_mtp_flash_next_ffn{2560U,640U,512U,10U};
// Draft-only MTP MoE for the Q8_0 sidecar at a compiled geometry: Flash Next
// (hidden 2560, intermediate 640, 512 experts, top-10) or Qwen4 (2048, 512, 256,
// top-8), each plus the shared expert (hip_mtp_fast_moe_geometry_supported). Two launches replace the
// per-slot generic kernels: (1) gate+up+SiLU for the top-k routed slots and the
// shared expert (plus the shared sigmoid gate) in one grid, wave per row;
// (2) grouped down over all top-k+1 slots, route/shared-gate weighted, written once
// as BF16 into the MoE output. Reduction order differs from the exact path, so
// only draft acceptance can change; replay and teacher rows keep exact kernels.
struct HipMtpFastMoeViews {
    const std::uint16_t* input=nullptr;
    const std::uint32_t* routes=nullptr;
    const float* route_weights=nullptr;
    const void *gate=nullptr,*up=nullptr,*down=nullptr;
    const void *shared_gate=nullptr,*shared_up=nullptr,*shared_down=nullptr;
    const float* shared_scalar=nullptr;
    float* workspace=nullptr;          // hip_mtp_fast_moe_workspace_floats_for(geometry)
    std::uint16_t* output=nullptr;     // BF16[hidden], may alias input
    std::uint32_t* status=nullptr;     // first-error word; invalid routes set bit 0
    HipMtpFfnGeometry geometry=hip_mtp_flash_next_ffn;
    const std::uint32_t* halt=nullptr; // stage gate (MtpNativeContext::halt), nullptr = ungated
};
// The geometries the fast MoE is compiled for; the launchers throw std::invalid_argument for any other.
[[nodiscard]] constexpr bool hip_mtp_fast_moe_geometry_supported(const HipMtpFfnGeometry& g) noexcept {
    return (g.hidden==2560U && g.intermediate==640U && g.experts==512U && g.top_k==10U) ||
        (g.hidden==2048U && g.intermediate==512U && g.experts==256U && g.top_k==8U);
}
[[nodiscard]] constexpr std::uint64_t hip_mtp_fast_moe_workspace_floats_for(const HipMtpFfnGeometry& g) noexcept {
    return (static_cast<std::uint64_t>(g.top_k)+1U)*g.intermediate+1U;
}
inline constexpr std::uint32_t hip_mtp_fast_moe_workspace_floats=11U*640U+1U;
static_assert(hip_mtp_fast_moe_workspace_floats==7041U &&
    hip_mtp_fast_moe_workspace_floats_for(hip_mtp_flash_next_ffn)==hip_mtp_fast_moe_workspace_floats,
    "the Flash Next fast MoE keeps its 7041-float workspace");
// Draft-only Q8_0 GEMV y[rows]=W[rows][width]*x, one wave per row (lanes own
// 8-column groups, then a wave tree). Input BF16 or F32, output F32 or BF16 RNE.
// width must be a multiple of 32. first_row offsets the full input bank
// after Q4 lookup. output already points to the first local destination.
// any_order drops the barrier bit: the caller guarantees independence from the kernel queued before.
void launch_hip_mtp_draft_q8_gemv(const void* input,bool input_bf16,const void* q8,std::uint32_t width,
    std::uint32_t rows,void* output,bool output_bf16,void* stream,bool any_order=false,const std::uint32_t* halt=nullptr,
    std::uint32_t first_row=0);
void launch_hip_mtp_fast_moe(const HipMtpFastMoeViews&,void* stream,spec::MtpSelectorExchange* pair=nullptr);
// Multi-session draft batch (STRIX_MTP_DRAFT_BATCH): at most this many tokens (one per session) per batched step.
inline constexpr std::uint32_t hip_mtp_draft_batch_rows=8U;
// Batched draft GEMV: up to three weight segments sharing one width (outputs first[s]..first[s+1]-1 of the
// launch are rows of weights[s], written to output[s][t] for token t). Each token's output equals
// launch_hip_mtp_draft_q8_gemv on that token's input alone, bit for bit (same Q4 copy rule, same chains).
struct HipMtpDraftGemvRows {
    const void* weights[3]{};
    std::uint32_t first[4]{};
    std::uint32_t segments=0;
    const void* input[hip_mtp_draft_batch_rows]{};
    void* output[3][hip_mtp_draft_batch_rows]{};
    const std::uint32_t* halt[hip_mtp_draft_batch_rows]{}; // per-token stage gate, nullptr = ungated
};
void launch_hip_mtp_draft_q8_gemv_rows(const HipMtpDraftGemvRows&,std::uint32_t count,bool input_bf16,std::uint32_t width,
    bool output_bf16,void* stream);
// Batched fast MoE: token t runs launch_hip_mtp_fast_moe's Q4 kernels on views[t] (same blocks, same bits).
// Every view must carry the same supported geometry.
struct HipMtpFastMoeRows {HipMtpFastMoeViews views[hip_mtp_draft_batch_rows];};
void launch_hip_mtp_fast_moe_rows(std::span<const HipMtpFastMoeViews> views,void* stream);
// Draft-only Q4_0 copy of a Q8_0 tensor (elements % 32 == 0), converted on `stream` with the
// draft head's rule and kept for the process. The draft GEMV, fast MoE and fused input
// projection read the copy whenever every tensor they need has one.
void register_hip_mtp_draft_q4(const void* q8,std::uint64_t elements,void* stream,
    std::shared_ptr<const void> source_owner={},std::uint64_t generation=0,ModelContentIdentity content={});
const void* hip_mtp_draft_q4(const void* q8) noexcept;
// Which launchers read the registered copies. The batched draft launchers (prompt priming rows, the multi-session
// draft batch: launch_hip_mtp_input_fusion_{draft,prime}_rows, launch_hip_mtp_fast_moe_rows,
// launch_hip_mtp_draft_q8_gemv_rows) implement only the copy branch and always read them (hip_mtp_draft_q4). The
// one-token draft chain (launch_hip_mtp_draft_q8_gemv, the fast MoE, launch_hip_mtp_input_fusion_draft) reads them
// unless the drafter's projection storage is the loaded Q8_0 (spec::MtpDraftProjections::loaded), set by the runtime
// for the process (one drafter per process). Proposals only.
void set_hip_mtp_draft_q4_one_token(bool reads_copies) noexcept;
const void* hip_mtp_draft_q4_one_token(const void* q8) noexcept;
// Raw MTP HC mix (hidden 2560, 4 streams, rank 320, Q8 down/up, F32 norm): exact
// staged path (inject Q8 [4][10240]) or draft split-K/lane-chain path (inject F32
// [4][10240], 16-aligned). Null inject/injection for the head role. Workspace
// holds 10240+320 floats.
void enqueue_hip_mtp_hyper_mix_q8(const std::uint16_t* input,const float* norm,const void* down,const void* inject,const void* up,
    float* workspace,float* injection,std::uint16_t* output,float epsilon,bool draft,void* stream);
// The same raw mix at the target's HC geometry (hidden, streams, low rank; workspace hidden*streams+rank floats).
// The canonical geometry (2560, 4, 320) runs exactly the call above. Any other geometry runs the exact staged path
// (Q8 inject), whose kernels take the geometry at run time; the draft split-K / lane-chain forms are specialised to
// the canonical width and refuse it (draft=true throws).
struct HipMtpHyperGeometry {std::uint32_t hidden=0,streams=0,rank=0;};
void enqueue_hip_mtp_hyper_mix_q8(const HipMtpHyperGeometry&,const std::uint16_t* input,const float* norm,const void* down,
    const void* inject,const void* up,float* workspace,float* injection,std::uint16_t* output,float epsilon,bool draft,void* stream);
// The exact MTP HC envelope: hidden %32 and <= 4096, 2 or 4 streams, 1 <= rank <= 512.
[[nodiscard]] constexpr bool hip_mtp_hyper_geometry_valid(const HipMtpHyperGeometry& g) noexcept {
    return g.hidden && g.hidden<=4096U && g.hidden%32U==0U && (g.streams==2U || g.streams==4U) && g.rank && g.rank<=512U;
}
// Multi-session draft batch of enqueue_hip_mtp_hyper_mix_q8(..., draft=true, ...): row t is one session's draft HC
// mix (its input streams, workspace of hidden*streams+rank floats, 16-aligned, injection or null with inject, output)
// and equals the one-token draft mix bit for bit. Production draft branch only (hip_mtp_hyper_mix_draft_rows_supported);
// the geometry is an entry of the core HC geometry list (strix/hc_split_geometry.hpp).
struct HipMtpHyperDraftRows {
    const std::uint16_t* input[hip_mtp_draft_batch_rows]{};
    std::uint16_t* output[hip_mtp_draft_batch_rows]{};
    float* workspace[hip_mtp_draft_batch_rows]{};
    float* injection[hip_mtp_draft_batch_rows]{};
};
void enqueue_hip_mtp_hyper_mix_q8_rows(const HipMtpHyperGeometry&,const HipMtpHyperDraftRows&,std::uint32_t count,
    const float* norm,const void* down,const float* inject,const void* up,float epsilon,void* stream);
// Flat Q8_0 -> F32 (elements % 32 == 0): out[i]=scale*code, the Q8 loader value.
void launch_hip_mtp_dequantize_q8(const void* q8,std::uint64_t elements,float* output,void* stream);
// Raw exact-path sequences behind the MTP routed/shared launchers (no owner
// checks), shared with the draft benchmark/fixture. The geometry is the target
// contract's (hidden, intermediate, experts, top-k); the kernels take it at run
// time. Routed temp needs 2*intermediate+hidden floats, shared workspace
// 2*intermediate floats. The overloads without a geometry run the Flash Next
// sidecar geometry (2560, 640, 512, 10) with the same launches as before.
void enqueue_hip_mtp_routed_experts_q8(const HipMtpFfnGeometry&,const std::uint16_t* input,const std::uint32_t* routes,
    const float* route_weights,const void* gate,const void* up,const void* down,float* temp,std::uint32_t* status,
    std::uint16_t* output,void* stream);
void enqueue_hip_mtp_shared_expert_q8(const HipMtpFfnGeometry&,const std::uint16_t* input,const void* gate,const void* up,
    const void* down,const void* scalar_gate,float* workspace,std::uint16_t* output,void* stream);
void enqueue_hip_mtp_routed_experts_q8(const std::uint16_t* input,const std::uint32_t* routes,const float* route_weights,
    const void* gate,const void* up,const void* down,float* temp,std::uint32_t* status,std::uint16_t* output,void* stream);
void enqueue_hip_mtp_shared_expert_q8(const std::uint16_t* input,const void* gate,const void* up,const void* down,
    const void* scalar_gate,float* workspace,std::uint16_t* output,void* stream);
// The exact MTP FFN envelope the owner launchers and host tests share: hidden %32 and <= 4096, intermediate %32 and
// <= 768, 1 <= top_k <= 16, experts >= top_k; and the workspaces it needs.
[[nodiscard]] constexpr bool hip_mtp_ffn_geometry_valid(const HipMtpFfnGeometry& g) noexcept {
    return g.hidden && g.hidden<=4096U && g.hidden%32U==0U && g.intermediate && g.intermediate<=768U &&
        g.intermediate%32U==0U && g.top_k && g.top_k<=16U && g.experts>=g.top_k;
}
[[nodiscard]] constexpr std::uint64_t hip_mtp_routed_temp_floats(const HipMtpFfnGeometry& g) noexcept {
    return 2ULL*g.intermediate+g.hidden;
}
[[nodiscard]] constexpr std::uint64_t hip_mtp_shared_workspace_floats(const HipMtpFfnGeometry& g) noexcept {
    return 2ULL*g.intermediate;
}
static_assert(hip_mtp_routed_temp_floats(hip_mtp_flash_next_ffn)==3840U && hip_mtp_shared_workspace_floats(hip_mtp_flash_next_ffn)==1280U,
    "the Flash Next sidecar keeps its 3840 / 1280 float workspaces");
} // namespace strix
