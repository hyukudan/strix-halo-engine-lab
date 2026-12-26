#pragma once
// Hy4-flash DFly2 drafter: the shard's tensors laid out as Hy4 blocks for the device forward (host, no device types).
// Model data only: the draft layers ARE target DSA layers (same attention form, hy4_dfly_ref.hpp header), so draft
// layer i becomes block `first_block + i` with the target's GGUF tensor names and orientation ([outputs][inputs] rows,
// dims {inputs, outputs}); the device forward runs them through the target's own attention rows form.
//   input_layernorm -> attn_norm, q_a_proj -> attn_q_a, q_a_layernorm -> attn_q_a_norm, q_b_proj -> attn_q_b,
//   kv_a_proj_with_mqa -> attn_kv_a_mqa, kv_a_layernorm -> attn_kv_a_norm, linear_gate -> attn_gate,
//   kv_b_proj [H][nope + v][kv_lora] -> attn_k_b (per head [kv_lora][nope]: the K block transposed, the absorb form) and
//   attn_v_b (per head [v][kv_lora]), o_proj -> attn_output, post_proj_norm -> post_attention_norm,
//   learnable_sink_param -> attn_sinks, post_attention_layernorm -> ffn_norm, mlp.{gate,up,down}_proj -> ffn_{gate,up,down}
// Globals:
//   - mtp_fusion: dfly.enorm / dfly.hnorm / dfly.eh_proj.
//     * v4.0 (slot0): the slot-0 gate g is folded into eh_proj rows: eh_proj'[o][:] = g[o] * eh_proj[o][:], FP32 product
//       rounded once to BF16.
//     * v4.1 (fuse012): eh_proj is packed unfolded (shared across slots 0, 1, 2) together with F32 vectors
//       dfly.fusion_gate0 / dfly.fusion_gate1 / dfly.fusion_gate2.
//   - dfly.final_norm
//   - optional hidden_correction (when Geometry::has_hidden_correction):
//     dfly.hc_hnorm / dfly.hc_enorm / dfly.hc_gate / dfly.hc_up / dfly.hc_down.
//   - logit_correction (DFly2 v4.1, when Geometry::has_logit_correction):
//     dfly.lc_hnorm / dfly.lc_enorm / dfly.lc_gate / dfly.lc_up / dfly.lc_down / dfly.lc_out / dfly.lc_slot_scale.
//   - optional private LM head (when Geometry::has_own_lm_head, e.g. Hy4.1-flash-INT4): dfly.lm_head ({hidden, vocab}).
//   - optional confidence head: dfly.confidence.weight ({hidden, 1} for v4.0; {hidden + lc_rank, 1} for v4.1 with LC)
//     and dfly.confidence.bias ({1}).
// Norms and sinks are F32 (the device reads them as FP32 vectors); Linears BF16 (the shard's bits) or Q8_0 (strix/q8_0_rule.hpp
// on the BF16 values). The drafter's numerics change acceptance only, never an emitted id (the target verifies greedily).
#include "hy4/ref/hy4_dfly_ref.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strix::hy4::dfly {

enum class PackFormat : std::uint8_t { bf16, q8_0 };

inline constexpr std::uint32_t kGgmlF32 = 0U, kGgmlQ8_0 = 8U, kGgmlBf16 = 30U, kGgmlInt4G128 = 0xFFFF'0128U;

struct PackTensor {
    std::string name;                  // "blk.<b>.attn_q_a.weight" / "dfly.eh_proj"
    std::uint32_t ggml_type = 0;
    std::vector<std::uint64_t> dims;   // {inputs, outputs} (GGUF order); norms / sinks {n}
    std::vector<std::uint8_t> bytes;
};

struct Pack {
    std::uint32_t first_block = 0;
    std::uint32_t block = 6;
    bool attn_causal = true;
    bool attn_post_proj_norm = true;
    bool fuse012 = false;
    bool sample_from_anchor = false;
    bool has_hidden_correction = true;
    bool has_logit_correction = false;
    bool confidence_with_lc = false;
    bool has_own_lm_head = false;
    std::uint32_t lc_ff = 0, lc_rank = 0, lc_slots = 0;
    std::vector<PackTensor> tensors;
    [[nodiscard]] const PackTensor& at(const std::string& name) const;
    [[nodiscard]] bool has(const std::string& name) const noexcept;
    [[nodiscard]] std::uint64_t total_bytes() const;
};

// Pack the projections used by the forward, optionally including the draft confidence head.
// When `lc_out_native_int4` is true and the weight source exposes native 68 B/group int4_g128 row-blocks for
// logit_correction.out_proj, dfly.lc_out is stored in kGgmlInt4G128 (8.22 MB vs 16.43 MB Q8_0, zero requant error).
[[nodiscard]] Pack build_pack(const Geometry& g, Weights& w, std::uint32_t first_block, PackFormat format,
                              bool confidence = false, bool lc_out_native_int4 = false);
// Device name of draft layer i's tensor `suffix` ("attn_q_a.weight").
[[nodiscard]] std::string block_name(std::uint32_t first_block, std::uint32_t layer, const char* suffix);
[[nodiscard]] PackFormat parse_pack_format(const std::string& text);  // "bf16" | "q8"

}  // namespace strix::hy4::dfly
