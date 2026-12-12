#pragma once

// Launcher interface of the native MTP draft (shared-core layer): the device entry points the speculation layer (src/spec/mtp,
// src/core/mtp) calls on the target's draft head. The shared layer owns these declarations (no family header); the target
// family supplies the bodies (today the Qwen-shape HIP launchers: src/hip_embedding_launcher.hip,
// src/hip_moe_route_launcher.hip, src/hip_runtime_launchers.hip, src/hip_lm_head_launcher.hip), whose headers include
// this one. Source-only native MTP entry points; qualification is separate.

#include <cstdint>
#include <span>

namespace strix {

struct ModelContract;
struct MtpNativeContext;
struct MtpTensorView;
namespace mtp_draft_selector { struct Selection; }

// ---- embedding ----
void preflight_hip_mtp_embedding(const MtpNativeContext&,std::uint32_t token);
void launch_hip_mtp_embedding(const MtpNativeContext&,std::uint32_t token,void* stream);
// Same row load/store as above with the token read on device (sync-free draft
// chain); an out-of-vocabulary word reads row 0 and is rejected by its producer.
void launch_hip_mtp_embedding_device(const MtpNativeContext&,const std::uint32_t* token,void* stream);
// Multi-session draft batch: row t loads tokens[t] (a device token word, as launch_hip_mtp_embedding_device) or,
// when tokens[t] is null, the host token values[t] (as launch_hip_mtp_embedding); at most 8 contexts.
void launch_hip_mtp_embedding_rows(std::span<const MtpNativeContext> contexts,std::span<const std::uint32_t* const> tokens,
    std::span<const std::uint32_t> values,void* stream);
// Tiled prompt priming: row t loads host token tokens[t] into outputs[t] (BF16 [hidden]) with
// launch_hip_mtp_embedding's row load/store; one owner, at most 8 rows.
void launch_hip_mtp_embedding_rows_to(const MtpNativeContext&,std::span<const std::uint32_t> tokens,
    std::span<std::uint16_t* const> outputs,void* stream);

// ---- route ----
void preflight_hip_mtp_route(const MtpNativeContext&);
void launch_hip_mtp_route(const MtpNativeContext&,void* stream);
// Multi-session draft batch of launch_hip_mtp_route (staged production branch): each context's routes and
// weights equal its own launch, bit for bit; at most 8 contexts, on `stream` (ordered by the caller).
[[nodiscard]] bool hip_mtp_route_rows_supported();
void launch_hip_mtp_route_rows(std::span<const MtpNativeContext> contexts,void* stream);

// ---- inject / combine ----
enum class MtpInjectRole : unsigned { attention, mlp };
void preflight_hip_mtp_inject(const MtpNativeContext&,MtpInjectRole);
void launch_hip_mtp_inject(const MtpNativeContext&,MtpInjectRole,void* stream);
// Draft rows (at most 8 contexts). An MLP inject may also publish the same
// rounded BF16 elements directly to wide_current, saving the wide_next copy.
void launch_hip_mtp_inject_rows(std::span<const MtpNativeContext> contexts,MtpInjectRole,void* stream,bool publish=false);
void launch_hip_mtp_publish_next_rows(std::span<const MtpNativeContext> contexts,void* stream);
void preflight_hip_mtp_moe_combine(const MtpNativeContext&);
void launch_hip_mtp_moe_combine(const MtpNativeContext&,void* stream);

// ---- head ----
enum class HipMtpLmHeadRecipe : std::uint32_t {
    generic256=0,
    prefetch8_wave8_q8=1,
};
// Pure host recipe admission: no HIP calls or qualification. Unsupported fast
// geometry/format uses the original generic native MTP head. Actual launches
// still require the full retained-owner context and dynamic buffer checks.
[[nodiscard]] HipMtpLmHeadRecipe select_hip_mtp_lm_head_recipe(const ModelContract&,const MtpTensorView&);
[[nodiscard]] std::uint64_t hip_mtp_lm_head_profile_identity(const ModelContract&,const MtpTensorView&);
void preflight_hip_mtp_lm_head(const MtpNativeContext&);
void launch_hip_mtp_lm_head(const MtpNativeContext&,void* stream);
// Full-bank check before slicing: an offset pointer cannot identify a registered replacement.
[[nodiscard]] bool plain_q8_head_rows(const void* weights, std::uint32_t hidden, std::uint32_t vocab);
struct ExecutionBufferAddress;
// Native contiguous Q8_0 bank. Partial token indices are local to the slice.
void launch_hip_q8_head_rows_greedy_slice(const std::uint16_t* hidden, const void* bank, unsigned width,
    unsigned vocabulary, unsigned first, unsigned count, unsigned rows, ExecutionBufferAddress partials, void* stream);
// Raw MTP draft head over Q8_0 rows [rows][hidden]: the prefetch8 wave8 recipe
// above, so each row's logit is bit-identical to the same row of the full head.
// halt: stage gate word of an armed draft chain (every launched grid returns at entry once it is
// non-zero); nullptr = ungated.
void launch_hip_q8_head_rows(const std::uint16_t* hidden,const void* q8_rows,std::uint32_t hidden_size,
    std::uint32_t rows,float* logits,void* stream,const std::uint32_t* halt=nullptr);
// Same Q4G64 row format and R1 LM-head kernel as the target's TURBO head.
void launch_hip_q4_g64_head_rows(const std::uint16_t* hidden,const void* q4_rows,std::uint32_t hidden_size,
    std::uint32_t rows,float* logits,void* stream,const mtp_draft_selector::Selection&,bool fused);
// The same Q8_0 rows for 1..8 inputs (draft batch members sharing a gathered vocabulary prefix): the shared LM-head
// rows kernel reads each row once and gives every input the one-row launch's bits. Ungated (a member's chain cut
// only skips its argmax). False, with nothing launched, when the one-row form would read a registered compact copy
// of these rows or an input is not 16-byte aligned: the caller then runs launch_hip_q8_head_rows per input.
[[nodiscard]] bool launch_hip_q8_head_rows_shared(std::span<const std::uint16_t* const> hidden,std::span<float* const> logits,
    const void* q8_rows,std::uint32_t hidden_size,std::uint32_t rows,void* stream);

}  // namespace strix
