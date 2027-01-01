// Hy4-flash HIP forward (contract: hy4_hip_forward.hpp). Binding only: every stage calls a shared entry of
// hy4_hip_plan.hpp; the model data here are tensor names, the layer schedule and the Traits / presets.
// Compile with -ffp-contract=off -fno-fast-math -fhip-fp32-correctly-rounded-divide-sqrt (declared-arithmetic ops).
// The HIP runtime comes first: the shared weight sources call std::memcpy in device code, and <cstring>'s
// using-declaration sees the device overload only when the runtime was included before it.
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include <hip/hip_runtime.h>
#include "strix/serve/forward_graphs.hpp"
#include "hy4/hip/hy4_hip_forward.hpp"
#include "hy4/hip/hy4_hip_plan.hpp"
#include "hy4/hip/hy4_hip_rows.hpp"
#include "hy4/ref/hy4_dfly_pack.hpp"
#include "strix/hy4/tp_layout.hpp"
#include "strix/hip_token_sampling_device.hpp"

#include "attn_core/cache_rows.hpp"
#include "attn_core/dense_flash_prefill.hpp"
#include "attn_core/group_pool.hpp"
#include "attn_core/group_score_scan.hpp"
#include "attn_core/group_score_wmma.hpp"
#include "attn_core/group_select_kernel.hpp"
#include "attn_core/sparse_flash_mla.hpp"
#include "core/f16_dense_q8a8.hpp"
#include "core/hip_prompt_projection.hpp"
#include "core/hip_screened_head.hpp"
#include "core/hc_collapse_rms.hpp"
#include "core/hc_core.hpp"
#include "core/wmma_tiled.hpp"
#include "core/hip_range_weight_loader.hpp"
#include "core/hip_topk_candidates.hpp"
#include "spec/block/block_chain_hip.hpp"
#include "core/q8_0_transpose.hpp"
#include "engram/hip/inject_kernel.hpp"
#include "engram/hip/row_kernel.hpp"
#include "moe_core/compact_route_plan.hpp"
#include "moe_core/device_plan.hpp"
#include "moe_core/hip_moe_int4_g128_w4a4.hpp"
#include "moe_core/hip_router_bf16_hilo_wmma.hpp"
#include "moe_core/hip_router_f16_wmma.hpp"
#include "moe_core/route_wave_kernel.hpp"
#include "moe_core/route_tap_hip.hpp"
#include "ops/a8/a8_quant_device.hpp"
#include "ops/glu/glu_device.hpp"
#include "ops/glu/q8_rows_glu_pair.hpp"
#include "ops/norm/norm_presets.hpp"
#include "ops/rope/rope_device.hpp"
#include "strix/a8_row_pitch.hpp"
#include "strix/ds41_moe.hpp"
#include "exec/hip_run_ahead.hpp"
#include "strix/engram/read_ahead.hpp"
#include "strix/engram/row_reader.hpp"
#include "strix/engram/step_prefetch.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/hc/hc_contract.hpp"
#include "strix/hy4/presets.hpp"
#include "strix/hy4/tensor_source.hpp"
#include "strix/weight/formats/int4_g128.hpp"
#include "moe_core/grouped_iu4_g64.hpp"
#include "moe_core/grouped_iu4a4_gguf_steps.hpp"
#include "strix/model_data/hy4_flash.hpp"
#include "strix/hip_lowbit_iu4_copies.hpp"
#include "strix/profiles/hy4.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/numeric/f16_bits.hpp"
#include "strix/vision/mrope.hpp"
#include "strix/weight/calib_moments.hpp"
#include "strix/weight/host_lowbit_gptq.hpp"

#include <cstdio>
#include <fstream>
#include "core/hip_pair_gather.hpp"
#include "core/iu4_onfly.hpp"
#include "core/iu4_rows_plan.hpp"
#include "core/tp_join.hpp"
#include "hy4/hy4_rot_lut.hpp"
#include "moe_core/compact_route_plan.hpp"
#include "strix/hip_embedding_launcher.hpp"
#include "strix/hip_check.hpp"
#include "strix/core/hip_greedy_output.hpp"
#include "strix/hip_ggml_weight_formats.hpp"
#include "strix/hip_lm_head_launcher.hpp"
#include "strix/hip_rot_lut275_launcher.hpp"
#include "strix/hip_rot_lut325_launcher.hpp"
#include "strix/hip_rot_lut_family.hpp"
#include "strix/spec/mtp/hip_mtp_draft_head.hpp"
#include "xport/bf16_wire_hip.hpp"
#include "xport/tp_join_bf16_hip.hpp"
#include "../../hip_q8_rows_sites.hpp"
#include "strix/env_flags.hpp"
#include "strix/host_memory.hpp"
#include "strix/session/state_image.hpp"
#include "strix/hip_moe_a8_down.hpp"
#include "strix/hip_moe_int4_g128_ref.hpp"
#include "strix/hip_moe_q4k_a8_known_rows.hpp"
#include "strix/q51_known_rows.hpp"
#include "strix/hip_ds41_formats.hpp"
#include "strix/hip_moe_q4k_a8_probe.hpp"
#include "strix/moe/route_policy.hpp"
#include "strix/moe_a8_down_contract.hpp"
#include "strix/weight/bf16_storage.hpp"

#include <cstdio>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <iostream>
#include <cmath>
#include <cstring>
#include <exception>
#include <functional>
#include <initializer_list>
#include <map>
#include <mutex>
#include <set>
#include <unordered_map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::hy4::hipbind {
namespace {

namespace hcc = strix::core::hc;
namespace hcs = strix::hc;
namespace glu = strix::ops::glu;
namespace mla = strix::attn_core::sparse::mla;
namespace a8 = strix::moe_q4k_a8;
namespace htp = strix::hy4::tp;
namespace bf16_wire = strix::pair::bf16_wire;
namespace xbw = strix::xport::bf16_wire;
namespace w4_int4 = strix::moe_core::int4_g128_w4a4;

[[nodiscard]] const char* w4a4_int4_rule_name(strix::core::iu4a4_rot::WeightRule rule) noexcept {
    using Rule = strix::core::iu4a4_rot::WeightRule;
    switch (rule) {
    case Rule::amax: return "amax";
    case Rule::mse_clip: return "mse_clip";
    case Rule::mse_s16: return "mse_s16";
    }
    return "unknown";
}

[[nodiscard]] strix::core::iu4a4_rot::WeightRule parse_w4a4_int4_rule() {
    using Rule = strix::core::iu4a4_rot::WeightRule;
    const char* raw = strix::envcfg::text("STRIX_HY4_PF_W4A4_RULE");
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "amax") == 0) return Rule::amax;
    if (std::strcmp(raw, "mse_clip") == 0) return Rule::mse_clip;
    if (std::strcmp(raw, "mse_s16") == 0) return Rule::mse_s16;
    throw std::invalid_argument(std::string("STRIX_HY4_PF_W4A4_RULE=") + raw + ": expected amax, mse_clip, or mse_s16");
}

struct W4A4CsrPolicy {
    static constexpr unsigned kExperts = 512U;
    static constexpr unsigned kTopK = 16U;
    static constexpr unsigned kThreads = 1024U;
    static constexpr unsigned kAssignmentsPerWave = 64U;
    static constexpr unsigned kCountLimit = 65535U;
    static constexpr unsigned kHistogramBins = 8U;
    static constexpr unsigned kInvalid = 1U;
    static constexpr bool kCheckLaunch = true;
    struct Tables {
        unsigned* summary;
        unsigned* offsets;
        unsigned* touched;
        unsigned* rows;
        unsigned* slots;
        unsigned* experts;
        unsigned* begins;
    };
    struct View {
        const unsigned* routes;
        const float* route_weights;
        unsigned* status;
        unsigned top_k;
        Tables csr;
    };
    __device__ __forceinline__ static const Tables& tables(const View& v) { return v.csr; }
    __device__ __forceinline__ static const unsigned* routes(const View& v, unsigned r) {
        return v.routes + std::size_t{r} * v.top_k;
    }
    __device__ __forceinline__ static unsigned expert(const View& v, unsigned r, unsigned s) {
        return v.routes[std::size_t{r} * v.top_k + s];
    }
    __device__ __forceinline__ static unsigned status(const View& v, unsigned r) { return v.status[r]; }
    template <bool Certificate>
    __device__ __forceinline__ static bool invalid(const View& v, unsigned r, unsigned s, unsigned e, unsigned experts, bool& unsafe) {
        (void)unsafe;
        return e >= experts || !isfinite(v.route_weights[std::size_t{r} * v.top_k + s]);
    }
    __device__ __forceinline__ static void certificate(const View&) {}
    __device__ __forceinline__ static void failure(const View& v, unsigned t, unsigned bits, unsigned count, unsigned rows) {
        if (t == 0U && v.status != nullptr && rows != 0U) v.status[0] = bits;
        if (t < 32U) v.csr.summary[t] = t == 0U ? bits : t == 3U ? count : t == 6U ? rows : t == 7U ? 1U : 0U;
    }
    __device__ __forceinline__ static void summary(const View& v, unsigned t, unsigned status, unsigned touched, unsigned batches,
                                                   unsigned count, unsigned duplicates, unsigned maximum, unsigned rows, const unsigned* hist) {
        if (t < 32U) {
            v.csr.summary[t] = t == 0U ? status : t == 1U ? touched : t == 2U ? batches : t == 3U ? count
                             : t == 4U ? duplicates : t == 5U ? maximum : t == 6U ? rows : t == 7U ? 1U
                             : (t >= 8U && t < 24U) ? hist[t - 8U] : 0U;
        }
    }
};
using W4A4CsrPlan = strix::moe_core::device_plan::PackedPlan<W4A4CsrPolicy>;

void check(hipError_t e, const char* what) { strix::hip_check_prefixed("hy4 hip forward: ", e, what); }

#include "hy4_hip_views.inc"

constexpr std::uint32_t kTypeBf16 = 30U;  // GGML_TYPE_BF16 (the next-token block's storage)

// Row bytes of a GGUF tensor type from the shared format table (strix/gguf_reader.hpp tensor_type_geometry),
// or native INT4 g128 68 B/group row-blocks (kTensorTypeInt4G128).
std::uint64_t row_bytes(std::uint32_t type, std::uint64_t width) {
    if (type == strix::hy4::kTensorTypeInt4G128) return strix::weight::int4_g128::row_block_bytes(width);
    const auto g = strix::gguf::tensor_type_geometry(type);
    if (!g || g->block_elements == 0U) throw std::invalid_argument("hy4 hip forward: row bytes of GGUF type " + std::to_string(type));
    return width / g->block_elements * g->block_bytes;
}

// Resolves a Hy4 tensor storage tag (GGML type id or kTensorTypeInt4G128) into a shared MoE WeightOperand.
[[nodiscard]] constexpr a8::WeightOperand weight_operand_of(std::uint32_t type) noexcept {
    if (type == strix::hy4::kTensorTypeInt4G128) return a8::WeightOperand::int4_g128;
    return a8::operand_from_ggml_type(type);
}

struct DevMem {
    void* p = nullptr;
    DevMem() = default;
    explicit DevMem(std::size_t bytes) { check(hipMalloc(&p, bytes == 0 ? 4 : bytes), "hipMalloc"); }
    DevMem(DevMem&& o) noexcept : p(o.p) { o.p = nullptr; }
    DevMem& operator=(DevMem&& o) noexcept { std::swap(p, o.p); return *this; }
    DevMem(const DevMem&) = delete;
    DevMem& operator=(const DevMem&) = delete;
    ~DevMem() { if (p) (void)hipFree(p); }
    template <class T> T* as() const { return static_cast<T*>(p); }
};

struct Tensor {
    const std::uint8_t* p = nullptr;
    std::uint32_t type = 0;
    std::vector<std::uint64_t> dims;
    std::uint64_t bytes = 0;
    [[nodiscard]] const float* f() const { return reinterpret_cast<const float*>(p); }
};

std::string blk(std::uint32_t l, const char* name) { return "blk." + std::to_string(l) + "." + name; }

}  // namespace

struct Forward::Impl {
    Config c;
    std::uint32_t first = 0, last = 0, context = 0, pos = 0;
    std::vector<std::uint32_t> tokens;
    std::optional<strix::hy4::EngramRows> engram_hash;  // the shared Engram hash (absent without Engram layers)
    hipStream_t s = nullptr;
    LoadReport report;
    StepTimes times;
    bool timing = false;
    // STRIX_DECODE_FUSE (same switch name and default as the Qwen HIP decode): FFN input group + combine with the rounded
    // expert outputs (bits unchanged); 0 = the separate launches.
    bool decode_fuse = strix::envcfg::flag("STRIX_DECODE_FUSE", true);
    // STRIX_HY4_VERIFY_WINDOW: Engram and indexer token keys of a verify window as one launch set per stage (rows bitwise ==
    // the per-row path, ROWS_BITWISE 15/15; R8 verify -1.6 ms on gfx1151); 0 = the per-row launches.
    bool tail_verify = strix::envcfg::flag("STRIX_HY4_HIP_TAIL_VERIFY", false);
    bool verify_window = strix::envcfg::flag("STRIX_HY4_VERIFY_WINDOW", true);
    bool verify_combine_fuse = strix::envcfg::flag("STRIX_HY4_VERIFY_COMBINE_FUSE", true);
    // STRIX_HY4_FUSED_HC: shared fused HC mix_final + collapse + RMSNorm (core/hc_collapse_rms.hpp, bit-identical to
    // enqueue_mixes + enqueue_collapse + rmsnorm_kernel<NormTraits, 256>; cuts 2 launches per HC site: 168 per pass
    // across 42 layers + 2 for the head); 0/false = separate launches.
    bool trace_mtp_reads = strix::envcfg::strict_flag("STRIX_HY4_TRACE_MTP_READS", false);
    std::uint64_t mtp_reads = 0;
    bool fused_hc = strix::envcfg::strict_flag("STRIX_HY4_FUSED_HC", true);
    bool pf_trace = strix::envcfg::flag("STRIX_HY4_PF_TRACE", false);
    // Opt-in slow FP32 BASE reference for native int4_g128 routed experts (Chunk<int4_g128>, per-layer verification).
    bool int4_g128_fp32_ref = strix::envcfg::strict_flag("STRIX_HY4_INT4_G128_FP32_REF", false);
    // Opt-in W4A4 iu4 (fwht128, v_wmma_i32_16x16x16_iu4 @ 118.8 TOPS) MoE prefill for native int4_g128 checkpoints.
    bool pf_w4a4_int4 = strix::envcfg::strict_flag("STRIX_HY4_PF_W4A4_INT4", false);
    bool select_radix3 = strix::envcfg::strict_flag("STRIX_HY4_SELECT_RADIX3", true);
    unsigned skeys_tile = strix::envcfg::choice("STRIX_HY4_SKEYS_TILE", {"0", "256"}, 1) ? 256U : 0U;
    bool pf_index_wmma = strix::envcfg::strict_flag("STRIX_HY4_PF_INDEX_WMMA", true) &&
                         strix::attn_core::group_scan::wmma_device();
    // STRIX_HY4_PF_CONCAT: 0-ULP zero-copy sibling Q8A8 projection concatenation (0=off, 1=all attn siblings, 2=small siblings only).
    // Any value outside {0, 1, 2} is normalized to 0 (off).
    int pf_concat = []() {
        const int v = strix::envcfg::integer("STRIX_HY4_PF_CONCAT", 2);
        return (v == 0 || v == 1 || v == 2) ? v : 0;
    }();
    // STRIX_HY4_PF_GLU_A8: 0-ULP fused gate+up+SwiGLU(bf16)+A8 StoreA8<true, true> for shared/dense FFN prefill.
    bool pf_glu_a8 = strix::envcfg::flag("STRIX_HY4_PF_GLU_A8", true);
    // STRIX_HY4_PF_GATE_BF16: 0-ULP BF16 pr.gate storage + fused attn_v_b StoreSigmoidGateA8 / SigmoidGateBf16.
    bool pf_gate_bf16 = strix::envcfg::flag("STRIX_HY4_PF_GATE_BF16", true);
    // STRIX_HY4_PF_ROUTER_BF16_HILO: 2-term BF16 ColsHiLo WMMA router (exact resident BF16 weights, hi+lo FP32 x).
    bool pf_router_bf16_hilo = strix::envcfg::strict_flag("STRIX_HY4_PF_ROUTER_BF16_HILO", false);
    strix::core::iu4a4_rot::WeightRule w4a4_int4_rule = strix::core::iu4a4_rot::WeightRule::amax;
    unsigned w4a4_int4_phase_blocks = w4_int4::kPhaseBlocks;
    bool w4a4_int4_nt_weights = false;
    std::vector<std::optional<w4_int4::W4A4ExpertBank>> w4a4_int4_layers;
    bool w4a4_int4_replaced = false;
    // STRIX_HY4_ENGRAM_ASYNC: token-time 4-layer async Engram prefetch via AsyncPrefetcher + HipHostReady (EXACT, 0 = sync).
    bool engram_async = strix::envcfg::flag("STRIX_HY4_ENGRAM_ASYNC", true) &&
                        strix::engram::async_prefetch_enabled();

    std::vector<DevMem> mem;  // every allocation (weights, caches, workspace)
    std::map<std::string, Tensor> w;
    std::map<std::uint32_t, float*> engram_w1;  // [copy scale 4 x hidden | pre gamma hidden] per Engram layer
    bool store_epilogue = true;  // STRIX_HY4_Q8_STORE_EPILOGUE
    // Explicit candidate until the grouped attention projections pass the model identity check.
    bool attn_group = false;
    bool pf_expert_a8 = false;
    // Routed prefill experts on the shared integer W4A4 rot body (STRIX_MOE_EXPERT_GEMM=w4a4, FAST/TURBO, resolved by
    // strix/profiles/hy4.hpp): per A4 layer of the model's [moe.a4_policy] a LayerImage with the resident step table only;
    // the codes are encoded per pass from the stored experts into ONE layer scratch (build_w4a4).
    bool pf_w4a4 = false;
    std::vector<std::optional<strix::moe_core::grouped_iu4_g64::LayerImage>> w4a4_layers;
    bool prompt_q8_f16 = false;
    bool window_q8_f16 = false;
    // FAST router-f16-wmma-v1 (pf_router_wmma, explicit FAST/TURBO): FP16 images of the FP32 routers of this rank (by tensor
    // name, built once at load) and the overflow flags of one window ([rmax], zeroed, left zero by the fallback).
    bool pf_router_wmma = false;
    std::unordered_map<std::string, std::uint16_t*> router_w16;
    unsigned* router_flags = nullptr;
    bool pf_store_epilogue = true;  // STRIX_HY4_PF_STORE_EPILOGUE: prompt windows' bf16 epilogues in the producer's store (EXACT)
    bool q_image = false;           // pf_store_epilogue: K_b stores the bf16 query operand image in the GEMM (allocate_prompt)
    // Expanded-MHA prompt attention (FAST): one transposed K_b per sliding layer and
    // one window's BF16 K_nope / V images. The latent ring owns the entire history.
    bool pf_mha = false;
    std::vector<const std::uint8_t*> kb_t;
    std::uint16_t *mha_k = nullptr, *mha_v = nullptr;
    // STRIX_HY4_PF_A8_PRODUCER (EXACT, same bits): prompt windows' A8 operand rows stored by their producer (the site / q_a
    // norms, the sigmoid gate and SwiGLU in one quantiser pass) and reused by every Q8_0 consumer; kv latent norm on the
    // strided rows. Off = one quantiser pass per consumer, separate gate / SwiGLU passes, gather + norm + scatter.
    bool pf_a8_producer = true;
    // Pinned host staging of the decode step (host-to-device copies never wait for the stream; each slot is written once
    // per step and the step ends with a stream sync, so no slot is rewritten while its copy is pending).
    struct Staging {
        std::array<std::uint32_t, 4> pos;         // {position, rope slot 4g, closing group g, 0}
        std::uint32_t list_n[64];                 // dense-path list length, by layer
        std::uint32_t status[8 * 64];             // A8 probe / down status words (16-byte slots: [layer][probe, down][4])
    };
    Staging* stage = nullptr;
    std::uint8_t* engram_stage = nullptr;  // pinned: Engram n-gram rows, one slot of heads x engram_raw_row_bytes() per Engram ordinal
    std::uint32_t* dstatus_all = nullptr;  // device status words [layers][2][4] (A8 views are 16-byte aligned), zeroed once per step
    strix::engram::RowFormat engram_row_format{96U, strix::engram::RowScale::none};
    EngramTablesDesc engram_tables_desc;
    bool engram_use_i8_cache = false;
    mutable std::unique_ptr<strix::engram::RowReader> engram_reader;
    std::vector<std::uint64_t> engram_row_ids;
    std::vector<strix::engram::RowRequest> engram_row_requests;

    // Defer RowReader / PayloadCache allocation until after UMA KV caches and workspaces are allocated
    // so default_payload_cache_budget() observes real post-KV free memory and preserves >= 16 GiB headroom.
    void ensure_engram_reader() const {
        if (engram_reader || engram_tables_desc.empty()) return;
        strix::engram::ReaderOptions ro;
        ro.row_bytes = engram_tables_desc.row_format.bytes();
        ro.payload_cache_bytes = strix::engram::default_payload_cache_budget();
        ro.cache_i8_bf16 = engram_use_i8_cache;
        ro.disk_row_scale = engram_tables_desc.row_format.scale;
        if (engram_tables_desc.tables.size() == 1U) {
            engram_reader = std::make_unique<strix::engram::RowReader>(
                engram_tables_desc.tables.front().file, engram_tables_desc.tables, ro);
        } else {
            engram_reader = std::make_unique<strix::engram::RowReader>(engram_tables_desc.tables, ro);
        }
    }

    [[nodiscard]] std::size_t engram_raw_row_bytes() const noexcept {
        return engram_row_format.bytes() != 0U ? static_cast<std::size_t>(engram_row_format.bytes()) : std::size_t{c.engram_dim};
    }
    void fill_engram_requests(std::span<const std::uint32_t> toks, std::uint32_t q, std::uint32_t ordinal,
                              std::vector<std::uint64_t>& row_ids, std::vector<strix::engram::RowRequest>& req) const {
        const bool multi = engram_reader ? (engram_reader->table_count() > 1U) : (engram_tables_desc.tables.size() > 1U);
        if (multi) engram_hash->at_local(toks, q, ordinal, row_ids);
        else engram_hash->at(toks, q, ordinal, row_ids);
        const std::uint32_t table = multi ? ordinal : 0U;
        for (const auto r : row_ids) req.push_back({table, r});
    }
    void enqueue_engram_head_rms(const strix::engram::RowPrepView& pv) {
        if (engram_row_format.scale == strix::engram::RowScale::bf16) {
            strix::engram::hip::enqueue_row_prep<strix::engram::RowPrepForm::head_rms_bf16, strix::engram::RowScale::bf16, 96U>(pv, s);
        } else if (engram_row_format.scale == strix::engram::RowScale::i8_bf16_per_row) {
            strix::engram::hip::enqueue_row_prep<strix::engram::RowPrepForm::head_rms_bf16, strix::engram::RowScale::i8_bf16_per_row, 96U>(pv, s);
        } else {
            strix::engram::hip::enqueue_row_prep<strix::engram::RowPrepForm::head_rms_bf16, strix::engram::RowScale::none, 96U>(pv, s);
        }
    }

    // caches (bf16 rows) per layer; rope tables
    std::vector<std::uint16_t*> latent;
    std::vector<strix::attn::cache_rows::Rows> latent_rows;
    float *cos_idx = nullptr, *sin_idx = nullptr, *cos_swa = nullptr, *sin_swa = nullptr;
    // Multimodal per-slot image rows & KV-aligned M-RoPE table overrides (null / unallocated on text-only paths).
    struct SlotImage {
        struct Span {
            std::uint64_t first = 0;
            std::uint32_t count = 0;
            std::uint64_t row = 0;
        };
        std::uint64_t generation = 0;
        std::uint32_t native_from = 0;
        std::uint32_t override_until = 0;
        std::uint32_t token = 0;
        std::uint32_t row_count = 0;
        std::vector<Span> spans;
        std::uint16_t* rows = nullptr;  // device BF16 [row_count][hidden]
        std::vector<float> cos_idx, sin_idx, cos_swa, sin_swa;  // host [override_until][32]
        SlotImage() = default;
        SlotImage(const SlotImage&) = delete;
        SlotImage& operator=(const SlotImage&) = delete;
        ~SlotImage() {
            if (rows) (void)hipFree(rows);
        }
    };
    struct MropeTables {
        float *cos_idx = nullptr, *sin_idx = nullptr, *cos_swa = nullptr, *sin_swa = nullptr;
        std::uint32_t capacity = 0;
        std::uint32_t dirty = 0;
        std::uint64_t loaded_gen = 0;
        void free_all() noexcept {
            if (cos_idx) (void)hipFree(cos_idx);
            if (sin_idx) (void)hipFree(sin_idx);
            if (cos_swa) (void)hipFree(cos_swa);
            if (sin_swa) (void)hipFree(sin_swa);
            cos_idx = sin_idx = cos_swa = sin_swa = nullptr;
            capacity = dirty = 0;
            loaded_gen = 0;
        }
    } mrope;
    std::vector<std::shared_ptr<SlotImage>> slot_images;
    std::uint64_t next_image_gen = 1;

    [[nodiscard]] const SlotImage* slot_image(std::uint32_t slot) const noexcept {
        return slot < slot_images.size() ? slot_images[slot].get() : nullptr;
    }
    void clear_slot_image(std::uint32_t slot) {
        if (slot >= slot_images.size() || !slot_images[slot]) return;
        if (s) check(hipStreamSynchronize(s), "slot image clear sync");
        if (mrope.loaded_gen == slot_images[slot]->generation) mrope.loaded_gen = 0;
        slot_images[slot].reset();
    }
    void bind_slot_image(std::uint32_t slot, const strix::vision::ImagePromptPlan& plan,
                         const std::array<std::uint8_t, 32>& axis) {
        const std::uint32_t slots_avail = seqs.empty() ? 1U : static_cast<std::uint32_t>(seqs.size());
        if (slot >= slots_avail) throw std::out_of_range("hy4 hip forward: slot image slot out of range");
        if (slot_images.size() < slots_avail) slot_images.resize(slots_avail);
        clear_slot_image(slot);
        if (plan.empty()) return;
        if (plan.width != c.hidden || plan.token >= c.vocab)
            throw std::invalid_argument("hy4 hip forward: image plan width or token disagrees with model");
        if (c.qk_rope != 64U)
            throw std::invalid_argument("hy4 hip forward: M-RoPE binding expects qk_rope == 64");
        for (unsigned j = 0; j < 32U; ++j)
            if (axis[j] > 2U) throw std::invalid_argument("hy4 hip forward: M-RoPE axis out of range");
        const std::uint64_t native_from = plan.native_from();
        const std::uint64_t until = std::min<std::uint64_t>(plan.override_until(kIdxRatio), context);
        if (native_from > context || until > context)
            throw std::invalid_argument("hy4 hip forward: image prompt exceeds forward context");
        if (plan.positions.size() < until)
            throw std::invalid_argument("hy4 hip forward: image plan lacks KV-aligned M-RoPE positions");
        const std::size_t total_rows = plan.rows.size() / plan.width;
        if (total_rows == 0U || plan.rows.size() != total_rows * plan.width)
            throw std::invalid_argument("hy4 hip forward: invalid image row buffer");
        for (const auto& sp : plan.spans)
            if (sp.first + sp.count > native_from || sp.row + sp.count > total_rows)
                throw std::invalid_argument("hy4 hip forward: image span out of bounds");

        std::uint64_t max_coord = 0;
        for (std::uint64_t p = 0; p < until; ++p) {
            for (const auto v : plan.positions[static_cast<std::size_t>(p)]) {
                if (v < 0 || static_cast<std::uint64_t>(v) >= context)
                    throw std::invalid_argument("hy4 hip forward: M-RoPE position outside forward context");
                max_coord = std::max<std::uint64_t>(max_coord, static_cast<std::uint64_t>(v));
            }
        }
        auto img = std::make_shared<SlotImage>();
        img->generation = next_image_gen++;
        img->native_from = static_cast<std::uint32_t>(native_from);
        img->override_until = static_cast<std::uint32_t>(until);
        img->token = plan.token;
        img->row_count = static_cast<std::uint32_t>(total_rows);
        img->spans.reserve(plan.spans.size());
        for (const auto& sp : plan.spans) img->spans.push_back({sp.first, sp.count, sp.row});

        const std::uint32_t pairs = c.qk_rope / 2U;
        const auto native_extent = static_cast<std::uint32_t>(max_coord + 1U);
        const std::span<const std::array<std::int64_t, 3>> pos_span(plan.positions.data(), img->override_until);
        const auto gather_pair = [&](float theta, std::vector<float>& out_cos, std::vector<float>& out_sin) {
            std::vector<float> nc(std::size_t{native_extent} * pairs), ns(std::size_t{native_extent} * pairs);
            strix::ops::rope::build_native_table(theta, pairs, 0U, native_extent, strix::ops::rope::Round::bf16,
                                                 nc.data(), ns.data());
            out_cos.resize(std::size_t{img->override_until} * pairs);
            out_sin.resize(std::size_t{img->override_until} * pairs);
            strix::vision::mrope_gather_split_rows<32>(nc, ns, pos_span, axis, out_cos, out_sin);
        };
        gather_pair(c.rope_theta_indexed, img->cos_idx, img->sin_idx);
        gather_pair(c.rope_theta_sliding, img->cos_swa, img->sin_swa);

        const std::size_t row_bytes = plan.rows.size() * sizeof(std::uint16_t);
        check(hipMalloc(&img->rows, row_bytes), "hy4 slot image rows alloc");
        check(hipMemcpyAsync(img->rows, plan.rows.data(), row_bytes, hipMemcpyHostToDevice, s),
              "hy4 slot image rows upload");
        check(hipStreamSynchronize(s), "hy4 slot image upload sync");
        slot_images[slot] = std::move(img);
    }
    void ensure_mrope_loaded(const SlotImage& img, std::uint32_t min_rows) {
        const std::uint32_t pairs = c.qk_rope / 2U;
        const std::uint32_t want = std::min(context, std::max(img.override_until, min_rows));
        if (want > mrope.capacity) {
            check(hipStreamSynchronize(s), "mrope grow sync");
            mrope.free_all();
            const std::uint32_t cap = std::min(context, std::max(want, std::min(context, 4096U)));
            const std::size_t bytes = std::size_t{cap} * pairs * sizeof(float);
            check(hipMalloc(&mrope.cos_idx, bytes), "mrope cos_idx alloc");
            check(hipMalloc(&mrope.sin_idx, bytes), "mrope sin_idx alloc");
            check(hipMalloc(&mrope.cos_swa, bytes), "mrope cos_swa alloc");
            check(hipMalloc(&mrope.sin_swa, bytes), "mrope sin_swa alloc");
            check(hipMemcpyAsync(mrope.cos_idx, cos_idx, bytes, hipMemcpyDeviceToDevice, s), "mrope cos_idx init");
            check(hipMemcpyAsync(mrope.sin_idx, sin_idx, bytes, hipMemcpyDeviceToDevice, s), "mrope sin_idx init");
            check(hipMemcpyAsync(mrope.cos_swa, cos_swa, bytes, hipMemcpyDeviceToDevice, s), "mrope cos_swa init");
            check(hipMemcpyAsync(mrope.sin_swa, sin_swa, bytes, hipMemcpyDeviceToDevice, s), "mrope sin_swa init");
            mrope.capacity = cap;
            mrope.dirty = 0;
            mrope.loaded_gen = 0;
        }
        if (mrope.loaded_gen == img.generation) return;
        if (mrope.dirty > img.override_until) {
            const std::size_t off = std::size_t{img.override_until} * pairs;
            const std::size_t bytes = std::size_t{mrope.dirty - img.override_until} * pairs * sizeof(float);
            check(hipMemcpyAsync(mrope.cos_idx + off, cos_idx + off, bytes, hipMemcpyDeviceToDevice, s), "mrope cos_idx restore");
            check(hipMemcpyAsync(mrope.sin_idx + off, sin_idx + off, bytes, hipMemcpyDeviceToDevice, s), "mrope sin_idx restore");
            check(hipMemcpyAsync(mrope.cos_swa + off, cos_swa + off, bytes, hipMemcpyDeviceToDevice, s), "mrope cos_swa restore");
            check(hipMemcpyAsync(mrope.sin_swa + off, sin_swa + off, bytes, hipMemcpyDeviceToDevice, s), "mrope sin_swa restore");
        }
        if (img.override_until != 0U) {
            const std::size_t bytes = std::size_t{img.override_until} * pairs * sizeof(float);
            check(hipMemcpyAsync(mrope.cos_idx, img.cos_idx.data(), bytes, hipMemcpyHostToDevice, s), "mrope cos_idx upload");
            check(hipMemcpyAsync(mrope.sin_idx, img.sin_idx.data(), bytes, hipMemcpyHostToDevice, s), "mrope sin_idx upload");
            check(hipMemcpyAsync(mrope.cos_swa, img.cos_swa.data(), bytes, hipMemcpyHostToDevice, s), "mrope cos_swa upload");
            check(hipMemcpyAsync(mrope.sin_swa, img.sin_swa.data(), bytes, hipMemcpyHostToDevice, s), "mrope sin_swa upload");
        }
        mrope.dirty = img.override_until;
        mrope.loaded_gen = img.generation;
    }
    [[nodiscard]] std::pair<const float*, const float*> rope_tables_for_slot(std::uint32_t slot, bool idx,
                                                                             std::uint32_t first_pos,
                                                                             std::uint32_t end_pos) {
        const auto* img = slot_image(slot);
        if (!img || first_pos >= img->override_until) {
            return idx ? std::pair<const float*, const float*>{cos_idx, sin_idx}
                       : std::pair<const float*, const float*>{cos_swa, sin_swa};
        }
        ensure_mrope_loaded(*img, std::max(img->override_until, end_pos));
        return idx ? std::pair<const float*, const float*>{mrope.cos_idx, mrope.sin_idx}
                   : std::pair<const float*, const float*>{mrope.cos_swa, mrope.sin_swa};
    }
    [[nodiscard]] static std::optional<std::uint32_t> find_image_row(const SlotImage& img,
                                                                     std::uint32_t position) noexcept {
        for (const auto& sp : img.spans) {
            if (position >= sp.first && position - sp.first < sp.count)
                return static_cast<std::uint32_t>(sp.row + (position - sp.first));
        }
        return std::nullopt;
    }
    [[nodiscard]] bool is_image_position(std::uint32_t position) const noexcept {
        const auto* img = slot_image(bound);
        return img != nullptr && position < img->native_from && find_image_row(*img, position).has_value();
    }
    [[nodiscard]] std::uint32_t engram_token_at(std::uint32_t position, std::uint32_t tok) const noexcept {
        return is_image_position(position) ? strix::engram::dead_token(tok) : tok;
    }
    [[nodiscard]] bool engram_position_off(std::uint32_t position, std::uint32_t tok) const noexcept {
        return tok == c.pad_token || is_image_position(position);
    }
    // Overwrites any rows whose position lies in `img->spans` with the slot's BF16 image rows widened to FP32
    // via the shared launch_hip_embedding_rows (zero new device kernels; no-op when img == nullptr).
    void splice_image_embeddings_range(const SlotImage* img, const std::uint32_t* toks, std::uint32_t pos0,
                                       std::uint32_t count, std::uint32_t copies, float* dst) {
        if (!img || count == 0U || pos0 >= img->native_from) return;
        const HipEmbeddingTable img_table{img->rows, kTypeBf16, c.hidden, img->row_count};
        std::vector<std::uint32_t> run;
        for (std::uint32_t r = 0; r < count;) {
            const auto row = find_image_row(*img, pos0 + r);
            if (!row) {
                ++r;
                continue;
            }
            const std::uint32_t r0 = r;
            run.clear();
            while (r < count) {
                const auto cur = find_image_row(*img, pos0 + r);
                if (!cur) break;
                if (toks && toks[r] != img->token)
                    throw std::invalid_argument("hy4 hip forward: replaced image position does not carry image token");
                for (std::uint32_t k = 0; k < copies; ++k) run.push_back(*cur);
                ++r;
            }
            launch_hip_embedding_rows(img_table, HipActivationStorage::fp32, run,
                                      dst + std::size_t{r0} * copies * c.hidden, c.hidden, s);
        }
    }
    // indexer (indexed layers, hy4_hip_plan layer_caches): token-key ring, group-key cache by group; shared scratch
    std::vector<std::uint16_t*> tkeys, gkeys;
    std::vector<strix::attn::cache_rows::Rows> tk_rows;
    float *ik = nullptr, *pooled = nullptr, *iq = nullptr, *hwraw = nullptr;
    std::uint32_t *skeys = nullptr, *hist0 = nullptr, *ilist = nullptr;
    std::uint32_t group_cap = 0;            // group-key rows per layer (context / 4, rounded up)
    // Cross-position device state of the target (state image regions, in allocation order): every cache row a step
    // reads, nothing else carries from one position to the next (rope tables are static, Engram reads `tokens`).
    struct StateRegion {
        std::string name;
        void* p;
        std::size_t bytes;
    };
    std::vector<StateRegion> state_regions;
    std::uint32_t state_launch_rows = 0;
    std::array<std::uint32_t, 4> hpos{};    // uploaded to dpos: {position, rope slot 4g, closing group g, 0}
    // ---- slots (Forward::configure_slots): the per-sequence state is {latent, tkeys, gkeys, pos, tokens}; the members
    // above hold the BOUND slot's, seqs[s] holds every other slot's (seqs[bound] is empty). bind_slot swaps host pointers.
    struct SlotSeq {
        std::vector<std::uint16_t*> latent, tkeys, gkeys;
        std::uint32_t pos = 0;
        std::vector<std::uint32_t> tokens;
    };
    std::map<const void*, std::size_t> seq_bytes;  // bytes of every per-sequence cache allocation (text layers + next-token block)
    std::vector<SlotSeq> seqs;
    std::uint32_t bound = 0;
    strix::session::SlotBook book;
    float* slot_hidden = nullptr;        // [verify_rows][hidden]: output_norm rows of the last rows pass (stable copy)
    float* slot_ph = nullptr;            // [prefill_cap][hidden]: output_norm rows of the last prompt piece (next-token block on)
    std::uint32_t slot_prefill_cap = 0;
    std::uint64_t slot_cache_bytes = 0;        // device bytes of the caches of slots 1 .. n-1
    std::vector<std::uint32_t> slot_row_slot;  // slot of every row of the current multi-group pass
    std::vector<float> slot_last;              // host logits of the last prompt piece's last row (slot_prompt)
    void bind_slot(std::uint32_t slot) {
        if (slot == bound) return;
        if (slot >= seqs.size()) throw std::out_of_range("hy4 hip forward: slot out of range");
        auto swap_into = [this](SlotSeq& q) {
            std::swap(latent, q.latent);
            std::swap(tkeys, q.tkeys);
            std::swap(gkeys, q.gkeys);
            std::swap(pos, q.pos);
            std::swap(tokens, q.tokens);
        };
        swap_into(seqs[bound]);  // the members -> the bound slot's storage
        swap_into(seqs[slot]);   // slot's storage -> the members
        bound = slot;
    }

    // workspace
    float *x0 = nullptr, *x1 = nullptr, *u = nullptr, *xn = nullptr, *f = nullptr, *partial = nullptr;
    hcc::MixRow<kSub>* mix = nullptr;
    hcc::MixRow<kHead>* mixh = nullptr;
    float *gate = nullptr, *qa = nullptr, *qv = nullptr, *ckv = nullptr, *qfull = nullptr, *olat = nullptr, *o = nullptr;
    std::uint16_t* qt = nullptr;
    float *g = nullptr, *up = nullptr, *act = nullptr;
    float *rlog = nullptr, *rw = nullptr, *z = nullptr, *pout = nullptr, *rawdots = nullptr, *acc = nullptr, *routed = nullptr,
          *shared = nullptr;
    std::uint32_t* ids = nullptr;
    std::int8_t *pcodes = nullptr, *dcodes = nullptr;
    float *pdeltas = nullptr, *psums = nullptr, *ddeltas = nullptr, *dsums = nullptr;
    std::uint32_t *flag = nullptr, *dpos = nullptr, *iota = nullptr, *list_n = nullptr;
    std::uint8_t* erows = nullptr;
    float *e = nullptr, *kvout = nullptr, *logits_d = nullptr;
    std::unique_ptr<HipTokenSamplerDevice> token_sampler;
    std::vector<float> logits, empty;
    std::uint8_t* greedy_partials = nullptr;  // shared device greedy (strix/hip_generation_output.hpp) scratch, one row
    std::uint64_t greedy_bytes = 0;
    strix::HipGreedyRowsReply* greedy_reply = nullptr;
    strix::HipGreedyRowsReply* greedy_device_reply = nullptr;  // device pointer to greedy_reply (graph-capture safe)
    struct VrowsGraphKey {
        strix::exec::WidthGraphShape shape;
        const float* input;
        bool expert_union;
        std::uint32_t world = 1U;
        bool ar85 = false;
        bool ep2 = false;
        std::uint64_t epoch = 0U;
        bool operator==(const VrowsGraphKey&) const = default;
    };
    using VrowsGraphs = strix::serve::ForwardGraphs<VrowsGraphKey, 2U * strix::exec::kWidthGraphCacheEntries>;
    // One FFN stage per local layer and one output stage, shared across decode (C1) and verify/cohort passes.
    std::optional<VrowsGraphs> vrows_graphs;
    template <class Work>
    void run_vrows_stage(VrowsGraphs::Programs* programs, std::size_t stage_index, Work&& work) {
        if (!programs) work();
        else vrows_graphs->run(programs, stage_index, s, work);
    }
    std::uint32_t greedy_token = 0;

    // exact tensor parallelism (Forward::enable_tp; strix/hy4/tp_layout.hpp): world 1 = the one-node step, unchanged
    struct Tp {
        std::uint32_t rank = 0, world = 1;
        Forward::TpGather gather;
        float* moe = nullptr;  // [2][slot] MoE gather buffer (tp::moe layout)
        float* pick = nullptr;  // [2][2 * max(1, verify_rows)] 8 B/row per-rank split-argmax gather buffer
        std::uint64_t calls = 0;
        // verify rows under TP (hy4_hip_rows.inc *_vrows_tp): two [2][rows_slot] swap buffers used alternately (a join's
        // slots are placed before the buffer is swapped again), this rank's routed slot ids of every row [verify_rows][top_k / 2]
        float* rows = nullptr;
        std::size_t rows_slot = 0;
        std::uint32_t flip = 0;
        std::uint32_t* tids = nullptr;
        // exact bfloat16 wire (strix/pair/bf16_wire.hpp; STRIX_HY4_TP_JOIN_BF16, default on): every join but the logits'
        // carries BF16-rounded shares, so only their high halves cross; two [2][wire_slot] wire buffers used alternately
        bool bf16 = true;
        strix::pair::WireRing<std::uint16_t> wire;
        std::uint16_t* rows_wire = nullptr;  // the wire of the last tp_rows_swap (its tp_rows_place reads it)
        // opt-in INT8_G256 wire (strix/pair/int8_g256_wire.hpp; STRIX_TP2_WIRE_INT8 / STRIX_TP_INT8_WIRE / TURBO)
        bool int8_wire = false;
        strix::pair::WireRing<std::uint32_t> wire_i8;
        std::uint32_t* rows_wire_i8 = nullptr;
        // TP2 Push-2 85-collective column-split AllReduce plan (STRIX_HY4_TP_ALLREDUCE85 / FAST / TURBO; 128 -> 85 collectives).
        struct ColSplitWeight {
            const std::uint8_t* p = nullptr;
            std::uint32_t in_cols = 0;
            std::uint32_t out_rows = 0;
        };
        htp::AllReduce85Plan ar85{};
        std::vector<ColSplitWeight> ar85_attn_out;
        std::vector<ColSplitWeight> ar85_ffn_down;
        float* ar85_f32 = nullptr;
        strix::pair::WireRing<std::uint32_t> ar85_i8;
        float* trw = nullptr;
        // TP2/EP2 expert-ID sharding (IdEp2Plan: Rank 0 -> [0, experts/2), Rank 1 -> [experts/2, experts)).
        // Gated behind STRIX_HY4_TP_EP2=1 (default false); frees half of trunk MoE expert weights per node.
        htp::IdEp2Plan ep2{};
        bool ep2_sharded = false;          // true once trunk MoE expert tensors hold only [expert_first, expert_end)
        std::int32_t ep2_loaded_rank = -1; // rank if sharded at load() time, else -1
        std::uint64_t ep2_saved_bytes = 0; // bytes saved on this rank (either skipped at load or freed at enable_tp)
        std::uint8_t* ep2_plan = nullptr;  // R=1 union plan scratch for step() / run_step_ffn_tp() under EP2
        // Split TP2 verify head for greedy passes (STRIX_HY4_TP_VERIFY_SPLIT_HEAD, default on; both ranks must agree).
        bool verify_split_head = true;
        // Segmented HIP graphs around TP2 collective boundaries (STRIX_HY4_TP_WIDTH_GRAPHS, default on; 0 rollback).
        bool width_graphs = true;
        // TP2 cross-node Engram ordinal sharding (STRIX_HY4_ENGRAM_TP_SHARD, default on; both ranks must agree):
        // Rank 0 reads/caches ordinals {0,2}, Rank 1 reads/caches {1,3}; pairs exchange piggybacked on L0/L10 joins.
        bool engram_shard = true;
        std::uint8_t* engram_wire = nullptr;    // [2][2][engram_wire_slot] ping-pong device swap buffers
        std::size_t engram_wire_slot = 0;
        std::uint32_t engram_wire_flip = 0;
        std::uint8_t* engram_remote = nullptr;  // [engram_layers][engram_remote_stride] peer-exchanged raw rows
        std::size_t engram_remote_stride = 0;
        std::uint8_t* rows_piggy_buf = nullptr; // active piggyback buffer for tp_rows_place (null = regular path)
        std::size_t rows_piggy_stride = 0;      // per-rank byte stride in rows_piggy_buf
        std::uint64_t ownership_epoch = 0;      // ClusterHandoff epoch for graph keying across world flips
        std::uint64_t staged_epoch = 0;
    } tp;
    struct TpEngramExchange {
        bool active = false;
        std::uint32_t rows = 0;
        std::size_t ord_bytes = 0;
        htp::EngramShardPlan plan{};
        const strix::engram::StepPrefetch::Scope* job = nullptr;
        std::array<const std::uint8_t*, 8> local_host{};
        std::uint32_t waited_mask = 0;
        std::uint32_t exchanged_mask = 0;
        void reset() noexcept {
            active = false;
            rows = 0;
            ord_bytes = 0;
            plan = {};
            job = nullptr;
            local_host.fill(nullptr);
            waited_mask = 0;
            exchanged_mask = 0;
        }
    } tp_engram_ex;
    struct TpEngramExchangeGuard {
        TpEngramExchange& ex;
        explicit TpEngramExchangeGuard(TpEngramExchange& e) noexcept : ex(e) { ex.reset(); }
        ~TpEngramExchangeGuard() { ex.reset(); }
        TpEngramExchangeGuard(const TpEngramExchangeGuard&) = delete;
        TpEngramExchangeGuard& operator=(const TpEngramExchangeGuard&) = delete;
    };
    // The one-node form inside a TP rank for a scope: prefill (each rank runs the whole prompt), the next-token block
    // (the drafter), and dual-role ClusterHandoff local ownership (DP2, 0 B wire, 0 weight reload). Both ranks hold
    // the whole pack; no gather runs in the scope.
    struct TpOneNode {
        Tp& t;
        std::uint32_t world;
        explicit TpOneNode(Tp& state) noexcept : t(state), world(state.world) { t.world = 1U; }
        ~TpOneNode() noexcept { t.world = world; }
        TpOneNode(const TpOneNode&) = delete;
        TpOneNode& operator=(const TpOneNode&) = delete;
    };
    // Persistent TpOneNode scope held across ClusterOwnership::local epochs (destroyed before `tp`).
    std::optional<TpOneNode> tp_local_scope;

    // batched prompt (prompt_rows > 0): [rows][...] workspaces of one window; attn_k_b re-laid 256 wide per layer
    std::uint32_t rmax = 0;
    std::uint64_t prompt_window_band = 0;  // 0 = unbounded; >0 = longest prompt admitted to prompt windows
    // STRIX_ROT_LUT_PACK head, dense, and routed MoE stages (ForwardOptions::rot_lut; shared launchers
    // strix/hip_rot_lut_family.hpp, strix/hip_rot_lut325_launcher.hpp, strix/hip_rot_lut275_launcher.hpp).
    std::shared_ptr<const strix::weight::rot_lut::family::Binding> rot_binding;
    strix::hip_rot_lut::family::DevicePack rot_pack;
    strix::hip_rot_lut::MatrixView rot_head{};
    std::unordered_map<std::string, strix::hip_rot_lut::MatrixView> rot_dense;
    strix::hip_rot_lut::family::DecodeScratch rot_scratch{};
    std::uint32_t rot_rows = 0, rot_cols = 0;
    struct RotMoeLayer {
        unsigned bits = 0;  // 0: incumbent, 325: rot-lut325, 275: rot-lut275
        std::uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
    };
    std::vector<RotMoeLayer> rot_moe_layers;
    struct RotMoeWork {
        std::uint32_t cap_rows = 0;
        std::int8_t *x_codes = nullptr, *a_codes = nullptr;
        float *x_steps = nullptr, *act = nullptr, *a_steps = nullptr, *pair_out = nullptr, *raw_tile = nullptr;
        std::uint32_t *plan_count = nullptr, *plan_experts = nullptr, *plan_begins = nullptr;
        std::uint32_t *plan_rows = nullptr, *plan_inverse = nullptr;
    } rot_moe;
    bool head_q8_on = false;                // options.head_q8 (FAST row head_q8 of strix/profiles/hy4.hpp)
    const std::uint8_t* head_q8 = nullptr;  // Q8_0 copy shared by the output.weight projection sites
    // Auto-enabled EXACT Cauchy-Schwarz screened greedy LM head (core/hip_screened_head.hpp;
    // rollback: STRIX_HY4_SCREENED_LM_HEAD=0 or STRIX_SCREENED_HEAD=0), matching CUDA default.
    // Active on single-node greedy decode when output.weight is Q8_0 or BF16 and free VRAM headroom allows;
    // reset on enable_tp().
    bool screened_head_on = false;
    // Opt-in screened output head for verify passes of <= 4 rows (fast tier pending on-device exactness gate
    // verifying argmax matches full FP32 dense head). Default OFF: STRIX_HY4_HIP_VERIFY_SCREENED_HEAD=1.
    static constexpr std::uint32_t kVerifyScreenedMaxRows = 4U;
    bool verify_screened_head_on = false;
    std::unique_ptr<strix::core::hip_screened_head::ResidentScreen> screened_head;
    // TURBO decode_iu4 (strix/profiles/hy4.hpp): calibrated IU4 g64 copies of the admitted Q8_0 projection classes, from the
    // pack beside each GGUF part (shared binding strix/hip_lowbit_iu4_copies.hpp), registered in the shared q6p::iu4
    // registry. The stock q8_rows sites of linear() (decode step, drafter) and of the verify rows read them
    // (hip_q8_rows_iu4.hpp: one plan for every row count, so a verify row keeps the step's bits); the prompt windows (q8a8
    // rows) keep Q8_0. STRIX_IU4_TAP_DIR (calibration capture, shared tap): load-time copies only name the tensors, the run
    // computes with Q8_0 and records the input rows of those sites (strix-calib-moments-from-rows reads them).
    std::string iu4_set;  // options.decode_iu4: "" off, else '+'-separated classes
    struct Iu4Copies {
        std::vector<std::pair<const void*, std::shared_ptr<void>>> copies;  // (Q8_0 source, device copy lease)
        std::set<const void*> sources;
        Iu4Copies() = default;
        Iu4Copies(const Iu4Copies&) = delete;
        Iu4Copies& operator=(const Iu4Copies&) = delete;
        void clear() noexcept {
            for (const auto& [source, copy] : copies)
                strix::q6p::iu4::unregister_tensor(source, static_cast<const unsigned char*>(copy.get()));
            copies.clear();
            sources.clear();
        }
        ~Iu4Copies() { clear(); }
    } iu4;
    // FAST decode_q6 (strix/profiles/hy4.hpp): lossy 6-bit copies of the admitted Q8_0 classes, made at load by the shared
    // q6p::requantize_q8_0_q6p32 and registered in the shared q6p registry. Every q8_rows launch of at most 8 rows (decode
    // step, drafter, verify rows: kMaxVerifyRows = 8) reads them (q6_site: same copy for every row count); prompt windows
    // (q8a8 rows) keep Q8_0, like decode_iu4. A tensor with an IU4 copy takes no Q6 copy.
    std::string q6_set;  // options.decode_q6: "" off, else '+'-separated classes
    struct Q6Copies {
        std::vector<std::pair<const void*, void*>> copies;  // (Q8_0 source, device Q6P32 copy)
        std::set<const void*> sources;
        Q6Copies() = default;
        Q6Copies(const Q6Copies&) = delete;
        Q6Copies& operator=(const Q6Copies&) = delete;
        void clear() noexcept {
            if (copies.empty()) return;
            static_cast<void>(hipDeviceSynchronize());
            for (const auto& [source, copy] : copies) {
                strix::q6p::unregister_tensor(source, static_cast<const unsigned char*>(copy));
                static_cast<void>(hipFree(copy));
            }
            copies.clear();
            sources.clear();
        }
        ~Q6Copies() { clear(); }
    } q6;
    std::vector<std::filesystem::path> part_paths;  // GGUF parts or normalized HF checkpoint dir (sidecar discovery)
    strix::hy4::TensorSourceKind source_kind = strix::hy4::TensorSourceKind::gguf;
    bool seam_bf16 = strix::envcfg::flag("STRIX_HY4_SEAM_BF16", true);  // exact BF16 layer-pipeline seam (24,576 B/row)
    void* seam = nullptr;  // [rmax][4][hidden] BF16 (or FP32 when !seam_bf16) X rows of a layer-pipeline window (stage of a layer split only)
    [[nodiscard]] std::size_t seam_fp32_row_bytes() const noexcept { return 4U * std::size_t{c.hidden} * sizeof(float); }
    [[nodiscard]] std::size_t seam_wire_row_bytes() const noexcept {
        return strix::pair::layers::seam_wire_bytes(seam_fp32_row_bytes(), seam_format());
    }
    [[nodiscard]] strix::pair::layers::SeamFormat seam_format() const noexcept {
        return seam_bf16 ? strix::pair::layers::SeamFormat::bf16_exact : strix::pair::layers::SeamFormat::fp32;
    }
    struct PromptRows {
        float *x0 = nullptr, *x1 = nullptr, *u = nullptr, *xn = nullptr, *f = nullptr, *partial = nullptr;
        hcc::MixRow<kSub>* mix = nullptr;
        std::int8_t* codes = nullptr;
        float* deltas = nullptr;
        std::int32_t* sums = nullptr;
        float *gate = nullptr, *qa = nullptr, *qv = nullptr, *ckv = nullptr, *ckn = nullptr, *qfull = nullptr, *olat = nullptr, *o = nullptr;
        std::uint16_t *gate_bf16 = nullptr, *qt = nullptr, *zb = nullptr;
        std::size_t o_bytes = 0;
        float *g = nullptr, *up = nullptr, *act = nullptr, *rlog = nullptr, *rw = nullptr, *z = nullptr, *acc = nullptr, *routed = nullptr,
              *shared = nullptr;
        std::uint32_t *ids = nullptr, *status = nullptr;
        std::uint64_t* layer_fault = nullptr;  // [layers] folded first non-zero status per MoE layer (avoids 41 syncs/window)
        std::uint32_t* flag_host = nullptr;        // pinned host readback for `flag`
        std::uint64_t* layer_fault_host = nullptr; // pinned host readback for `pr.layer_fault`
        std::int8_t *mcodes = nullptr, *dcodes = nullptr;
        float *mdeltas = nullptr, *ddeltas = nullptr, *hout = nullptr, *rawdots = nullptr;
        std::uint16_t* compact_dots = nullptr;
        std::int32_t *msums = nullptr, *dsums = nullptr;
        std::uint8_t* csr = nullptr;
        std::uint8_t* w4a4_int4_ws = nullptr;
        std::size_t w4a4_int4_ws_bytes = 0U;
        unsigned* w4a4_csr_scratch = nullptr;
        std::int8_t *xcodes = nullptr, *qcodes = nullptr;  // pf_a8_producer: A8 rows of xn / qa (the norms' stores)
        float *xdeltas = nullptr, *qdeltas = nullptr;
        std::int32_t *xsums = nullptr, *qsums = nullptr;
        float *ik = nullptr, *pooled = nullptr, *iq = nullptr, *hwraw = nullptr;
        std::uint32_t *skeys = nullptr, *hist0 = nullptr, *ilist = nullptr, *list_n = nullptr, *iota4 = nullptr;
        std::uint32_t* qtail = nullptr;  // q_image: [k] = row of query row k's rope tail in pr.qt read as rope-wide rows
        std::uint8_t *erows = nullptr, *gate_off = nullptr, *gate_off_host = nullptr;
        float *e = nullptr, *kvout = nullptr;
        // Shared temporary sliding-window ring sized for prompt windows (rmax = 4096 -> 8,192 rows = 9 MiB total),
        // decoupling per-slot persistent SWA rings (1,024 rows = 33.75 MiB/slot) from prompt_rows (8x UMA savings).
        std::uint16_t* swa_latent = nullptr;
        std::uint32_t swa_ring = 0;
    } pr;
    // pf_a8_producer: A8 rows already stored for the FP32 rows [rows][width] at x (by the norm that wrote x, or by a pre-op
    // quantiser for rows never written as FP32). q8a8_rows takes a row range of a live slot instead of quantising; a slot is
    // dropped when a GEMM or a plain norm writes its rows.
    struct A8Slot {
        const float* x = nullptr;
        std::uint32_t rows = 0, width = 0;
        strix::ops::a8::Rows a8{};
    };
    A8Slot a8_xn, a8_qa, a8_pre;
    // Prompt-window Engram read-ahead, indexed by the window's start position.
    struct EngramWindow {
        std::uint32_t rows = 0;
        strix::engram::WindowReadAhead reads;
        EngramWindow(std::uint32_t count, strix::engram::ReadAhead& reader, std::span<const std::uint32_t> layers,
                     std::uint32_t first_layer, std::uint32_t last_layer, bool stagger)
            : rows(count), reads(reader, layers, first_layer, last_layer, stagger) {}
    };
    std::unique_ptr<strix::engram::ReadAhead> engram_ahead;  // outlives its windows, dies before engram_reader
    std::map<std::uint32_t, EngramWindow> engram_windows;
    const bool engram_stagger = strix::envcfg::flag("STRIX_ENGRAM_STAGGER", false, strix::EnvFlagMatch::exact);
    std::vector<std::uint32_t> status_host;
    std::vector<std::uint64_t> layer_fault_host;

    // next-token (MTP) block, block id c.layers (ForwardOptions::nextn): output rows, its workspace, the prompt sink
    struct Nextn {
        std::uint32_t* round_feed = nullptr;
        strix::HipGreedyRowsReply* round_picks = nullptr;
        bool on = false;
        std::uint32_t* top = nullptr;              // pinned host [kNextnRows]: the greedy id of a want_top row
        float *pre = nullptr, *post = nullptr;     // device [kNextnRows][hidden]
        float *x = nullptr, *cat = nullptr, *act = nullptr;  // [hidden] residual, [2 hidden] eh_proj input, [top_k][expert_ff]
        bool row_loop = false;                     // one row at a time (the rows form's identity reference)
        float *xr = nullptr, *catr = nullptr;      // rows form: [vr.max][hidden] residual rows, [vr.max][2 hidden] eh_proj input
        std::uint32_t* words = nullptr;            // rows form: pinned [kNextnRows][4] position words, one slot per row of a call
        Staging* stages = nullptr;  // pinned, one per row of a call: rows run with no host sync between them, so each row's
                                    // async uploads (position, dense list length) read their own slot
        std::vector<float> logits;                 // host copy of the last want_top row (nextn_logits)
        bool logits_ready = false;
        bool logits_full = false;                  // logits_d holds the last want_top row's full-head logits
        const float* last_post = nullptr;          // device row of the last want_top call (nextn_logits recompute)
        NextnHead head = NextnHead::full;
        bool tp = false;  // set_nextn_tp: the block runs tensor-parallel (both ranks call every nextn_rows)
        std::unique_ptr<strix::HipMtpDraftHead> q8, q4;  // shared draft heads (built at first use)
        float* ph = nullptr;                       // [rmax][hidden] prompt rows: output_norm(hc_head collapse)
        float* pu = nullptr;                       // [rmax][hidden] collapse
        hcc::MixRow<kHead>* mixh = nullptr;        // [rmax]
        float* partial = nullptr;
        std::function<void(const float*, std::uint32_t, std::uint32_t)> sink;
        bool prompt_kv = false;                    // set_prompt_kv: the windows write the block's prompt K/V (wide)
        bool defer_prompt_kv = false;
        std::uint32_t deferred_prompt_kv_rows = 0;
        std::uint32_t kv_written = 0;              // rows of the current sink call whose block K/V the window wrote
        float *we = nullptr, *wcat = nullptr;      // [rmax][hidden] e / x rows, [rmax][2 hidden] eh_proj input rows
    } nx;

    template <class T> T* alloc(std::size_t count) {
        mem.emplace_back(count * sizeof(T));
        return mem.back().as<T>();
    }
    bool free_device(const void* p) {
        if (!p) return false;
        for (auto it = mem.begin(); it != mem.end(); ++it) {
            if (it->p == p) {
                mem.erase(it);
                return true;
            }
        }
        return false;
    }

    const Tensor& t(const std::string& name) const {
        const auto it = w.find(name);
        if (it == w.end()) throw std::runtime_error("hy4 hip forward: tensor not loaded: " + name);
        return it->second;
    }

    [[nodiscard]] bool wanted(const std::string& name) const {
        if (name == "token_embd.weight") return first == 0U;
        if (name.rfind("output", 0) == 0) return last == c.layers;
        if (name.rfind("blk.", 0) != 0) return false;
        const auto layer = static_cast<std::uint32_t>(std::stoul(name.substr(4, name.find('.', 4) - 4)));
        if (nx.on && layer == c.layers) return true;  // the next-token block (whole-model rank only)
        return layer >= first && layer < last;
    }
    // per-block attention / FFN form: the text layers' arrays, else the next-token block's (hy4_host_ref State::heads_of)
    // DFly2 draft blocks (l > c.layers, hy4_hip_dfly.inc): the target's indexed 32-head DSA layer form, without an indexer
    [[nodiscard]] std::uint32_t heads_of(std::uint32_t l) const {
        return l < c.layers ? c.heads[l] : l == c.layers ? c.nextn_heads : 32U;
    }
    [[nodiscard]] bool indexed_of(std::uint32_t l) const { return l < c.layers ? c.indexed[l] != 0U : l == c.layers ? c.nextn_indexed != 0U : true; }
    [[nodiscard]] bool dense_of(std::uint32_t l) const { return l < c.layers && c.dense[l] != 0U; }

    void load(const strix::hy4::TensorSource& source, std::int32_t load_ep2_rank = -1) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto src_parts = source.part_paths();
        part_paths.assign(src_parts.begin(), src_parts.end());
        source_kind = source.kind();
        report.source_identity = source.identity_tag();
        for (const auto l : c.engram_layers)
            if (l >= first && l < last) engram_w1[l] = alloc<float>(5U * std::size_t{c.hidden});

        const bool try_load_ep2 = (load_ep2_rank == 0 || load_ep2_rank == 1) && rmax == 0U && first == 0U &&
                                  last == c.layers && !int4_g128_fp32_ref && c.experts >= 2U && (c.experts % 2U == 0U) &&
                                  rows::tp_ep2_enabled();
        const htp::IdEp2Plan load_ep2 =
            htp::make_id_ep2_plan(c.experts, try_load_ep2 ? static_cast<std::uint32_t>(load_ep2_rank) : 0U,
                                  try_load_ep2 ? 2U : 1U, try_load_ep2);
        const auto ep2_load_slice = [&](const std::string& name, std::uint32_t type,
                                        const std::vector<std::uint64_t>& dims, std::uint64_t byte_size,
                                        std::uint64_t& slice_off, std::uint64_t& slice_bytes,
                                        std::vector<std::uint64_t>& sharded_dims) -> bool {
            if (!load_ep2.active || dims.size() != 3U || dims[2] != c.experts || (byte_size % c.experts) != 0U)
                return false;
            if (name.rfind("blk.", 0) != 0) return false;
            const auto dot = name.find('.', 4);
            if (dot == std::string::npos) return false;
            const auto layer = static_cast<std::uint32_t>(std::stoul(name.substr(4, dot - 4)));
            if (layer >= c.layers || dense_of(layer)) return false;
            const std::string_view suffix = std::string_view(name).substr(dot + 1U);
            const a8::WeightOperand op = weight_operand_of(type);
            const bool gate_up = (suffix == "ffn_gate_exps.weight" || suffix == "ffn_up_exps.weight") &&
                                 (op == a8::WeightOperand::q4_k || op == a8::WeightOperand::int4_g128);
            const bool down = (suffix == "ffn_down_exps.weight") &&
                              (op == a8::WeightOperand::q4_k || op == a8::WeightOperand::q6_k ||
                               op == a8::WeightOperand::int4_g128);
            if (!gate_up && !down) return false;
            const std::uint64_t per_expert = byte_size / c.experts;
            slice_off = std::uint64_t{load_ep2.expert_first} * per_expert;
            slice_bytes = std::uint64_t{load_ep2.local_experts} * per_expert;
            sharded_dims = dims;
            sharded_dims[2] = load_ep2.local_experts;
            return true;
        };
        std::size_t ep2_load_sharded_tensors = 0U;

        const auto alloc_dst_for = [&](const std::string& name, std::uint64_t byte_size) -> std::uint8_t* {
            const auto dot = name.find(".engram_");
            if (dot != std::string::npos && (name.ends_with("engram_hc_scale.weight") || name.ends_with("engram_pre_gamma.weight"))) {
                const auto layer = static_cast<std::uint32_t>(std::stoul(name.substr(4, dot - 4)));
                float* w1 = engram_w1.at(layer);
                return reinterpret_cast<std::uint8_t*>(name.ends_with("hc_scale.weight") ? w1 : w1 + 4U * std::size_t{c.hidden});
            }
            return alloc<std::uint8_t>(byte_size);
        };

        if (source.kind() == strix::hy4::TensorSourceKind::gguf) {
            const bool compact_router = !pf_router_wmma && strix::envcfg::flag("STRIX_HY4_ROUTER_BF16", true, strix::EnvFlagMatch::exact);
            std::size_t compacted = 0, declined = 0;
            std::uint64_t saved_bytes = 0;
            std::vector<std::unique_ptr<strix::core::HipRangeWeightLoader>> loaders;
            loaders.reserve(part_paths.size());
            std::vector<std::optional<strix::core::FileWeightSource>> router_sources(part_paths.size());
            for (const auto& part : part_paths) {
                loaders.push_back(std::make_unique<strix::core::HipRangeWeightLoader>(part.string()));
            }
            for (const auto& desc : source.tensors()) {
                if (!wanted(desc.name)) continue;
                const auto loc = source.gguf_location(desc.name);
                if (!loc) throw std::runtime_error("hy4 hip forward: missing GGUF location for " + desc.name);
                auto& loader = loaders.at(loc->part_index);
                if (compact_router && !loader->options().hash && desc.ggml_type == 0U &&
                    desc.name.ends_with(".ffn_gate_inp.weight") && desc.dims.size() == 2U &&
                    desc.dims[0] == c.hidden && desc.dims[1] == c.experts &&
                    desc.byte_size / 4U == std::uint64_t{c.hidden} * c.experts && desc.byte_size % 4U == 0U) {
                    auto& rs = router_sources.at(loc->part_index);
                    if (!rs) rs.emplace(loc->part_path.string(), false);
                    std::vector<std::uint8_t> raw(static_cast<std::size_t>(desc.byte_size));
                    std::uint64_t done = 0;
                    while (done < desc.byte_size) {
                        const auto n = rs->read(loc->absolute_offset + done, desc.byte_size - done, raw.data() + done);
                        if (n == 0U) throw std::runtime_error("hy4 hip forward: short read of " + desc.name);
                        done += n;
                    }
                    const auto bytes = std::as_bytes(std::span(raw));
                    if (strix::weight::bf16_storage_exact(bytes)) {
                        std::vector<std::uint16_t> image(raw.size() / 4U);
                        strix::weight::copy_bf16_storage(bytes, image);
                        const auto storage_bytes = std::as_bytes(std::span(image)).size();
                        auto* device = alloc<std::uint8_t>(storage_bytes);
                        check(hipMemcpy(device, image.data(), storage_bytes, hipMemcpyHostToDevice), "compact router upload");
                        w[desc.name] = Tensor{device, 30U, desc.dims, storage_bytes};
                        report.bytes += desc.byte_size;
                        ++report.tensors;
                        ++compacted;
                        saved_bytes += desc.byte_size - storage_bytes;
                        continue;
                    }
                    ++declined;
                }
                std::uint64_t slice_off = 0U, slice_bytes = desc.byte_size;
                std::vector<std::uint64_t> sharded_dims;
                const bool sharded = ep2_load_slice(desc.name, desc.ggml_type, desc.dims, desc.byte_size,
                                                    slice_off, slice_bytes, sharded_dims);
                std::uint8_t* dst = alloc_dst_for(desc.name, slice_bytes);
                loader->load(loc->absolute_offset + slice_off, slice_bytes, dst);
                w[desc.name] = Tensor{dst, desc.ggml_type, sharded ? sharded_dims : desc.dims, slice_bytes};
                report.bytes += slice_bytes;
                if (sharded) {
                    tp.ep2_saved_bytes += (desc.byte_size - slice_bytes);
                    ++ep2_load_sharded_tensors;
                }
                ++report.tensors;
            }
            for (auto& l : loaders) {
                l->ready();
                report.queue_line += strix::core::weight_load_line(l->stats(), l->peak_pinned_bytes(), l->options()) + "\n";
            }
            if (compact_router) {
                report.queue_line += "router bf16 compacted=" + std::to_string(compacted) + " declined=" + std::to_string(declined) +
                                     " saved_device_bytes=" + std::to_string(saved_bytes) + "\n";
            }
        } else {
            // Streaming PackCheckpoint loader: bounded host chunks uploaded directly to device memory.
            for (const auto& desc : source.tensors()) {
                if (!wanted(desc.name)) continue;
                std::uint64_t slice_off = 0U, slice_bytes = desc.byte_size;
                std::vector<std::uint64_t> sharded_dims;
                const bool sharded = ep2_load_slice(desc.name, desc.ggml_type, desc.dims, desc.byte_size,
                                                    slice_off, slice_bytes, sharded_dims);
                std::uint8_t* dst = alloc_dst_for(desc.name, slice_bytes);
                const std::uint64_t slice_end = slice_off + slice_bytes;
                source.stream_tensor(desc.name, [&](std::uint64_t offset, std::span<const std::uint8_t> chunk) {
                    if (chunk.empty()) return;
                    if (!sharded) {
                        check(hipMemcpy(dst + offset, chunk.data(), chunk.size(), hipMemcpyHostToDevice),
                              "pack tensor stream upload");
                        return;
                    }
                    const std::uint64_t c_end = offset + chunk.size();
                    const std::uint64_t lo = std::max(offset, slice_off);
                    const std::uint64_t hi = std::min(c_end, slice_end);
                    if (lo < hi) {
                        check(hipMemcpy(dst + (lo - slice_off), chunk.data() + (lo - offset),
                                        static_cast<std::size_t>(hi - lo), hipMemcpyHostToDevice),
                              "pack tensor ep2 slice upload");
                    }
                });
                w[desc.name] = Tensor{dst, desc.ggml_type, sharded ? sharded_dims : desc.dims, slice_bytes};
                report.bytes += slice_bytes;
                if (sharded) {
                    tp.ep2_saved_bytes += (desc.byte_size - slice_bytes);
                    ++ep2_load_sharded_tensors;
                }
                ++report.tensors;
            }
            if (!report.source_identity.empty()) {
                report.queue_line += "tensor_source=" + report.source_identity + "\n";
            }
        }
        if (ep2_load_sharded_tensors != 0U) {
            tp.ep2_sharded = true;
            tp.ep2_loaded_rank = load_ep2_rank;
            report.queue_line += "ep2 load_sharded rank=" + std::to_string(load_ep2_rank) + " experts=[" +
                                 std::to_string(load_ep2.expert_first) + "," + std::to_string(load_ep2.expert_end) +
                                 ") tensors=" + std::to_string(ep2_load_sharded_tensors) + " saved_GiB=" +
                                 std::to_string(static_cast<double>(tp.ep2_saved_bytes) / 1073741824.0) + "\n";
        }
        // Record Engram table metadata and resolve the cache codec now so workspace sizing knows
        // engram_raw_row_bytes(), but defer RowReader / PayloadCache creation (ensure_engram_reader())
        // until after UMA KV caches, prompt/verify/DFly workspaces, and slots are allocated.
        const auto& et = source.engram_tables();
        if (!et.empty()) {
            engram_tables_desc = et;
            engram_use_i8_cache = (et.row_format.scale == strix::engram::RowScale::bf16) &&
                                  strix::engram::cache_i8_bf16_enabled();
            engram_row_format = engram_use_i8_cache
                ? strix::engram::RowFormat{et.row_format.elements, strix::engram::RowScale::i8_bf16_per_row}
                : et.row_format;
        }
        report.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        bool engram_here = false;
        for (const auto l : c.engram_layers) engram_here = engram_here || (l >= first && l < last);
        if (engram_here && engram_tables_desc.empty())
            throw std::runtime_error("hy4 hip forward: the pack has no Engram table");
    }

    void allocate() {
        const std::size_t h = c.hidden, hmax = 64U * c.v_head;
        x0 = alloc<float>(4U * h); x1 = alloc<float>(4U * h);
        u = alloc<float>(h); xn = alloc<float>(h); f = alloc<float>(h);
        partial = alloc<float>(std::max(hcc::mix_partial_floats<kSub>(1, c.hidden), hcc::mix_partial_floats<kHead>(1, c.hidden)));
        mix = alloc<hcc::MixRow<kSub>>(1); mixh = alloc<hcc::MixRow<kHead>>(1);
        gate = alloc<float>(hmax); qa = alloc<float>(c.q_lora); qv = alloc<float>(hmax);
        ckv = alloc<float>(c.kv_lora + c.qk_rope);
        qfull = alloc<float>(64U * std::size_t{c.kv_lora + c.qk_rope}); qt = alloc<std::uint16_t>(64U * std::size_t{c.kv_lora + c.qk_rope});
        olat = alloc<float>(64U * std::size_t{c.kv_lora}); o = alloc<float>(hmax);
        g = alloc<float>(c.dense_ff); up = alloc<float>(c.dense_ff); act = alloc<float>(c.dense_ff);
        rlog = alloc<float>(c.experts); rw = alloc<float>(c.top_k); ids = alloc<std::uint32_t>(c.top_k);
        z = alloc<float>(c.latent);
        pcodes = alloc<std::int8_t>(c.latent); pdeltas = alloc<float>(c.latent / 32U); psums = alloc<float>(c.latent / 32U);
        pout = alloc<float>(std::size_t{c.top_k} * 2U * c.expert_ff);
        dcodes = alloc<std::int8_t>(std::size_t{c.top_k} * c.expert_ff);
        ddeltas = alloc<float>(std::size_t{c.top_k} * c.expert_ff / 32U); dsums = alloc<float>(std::size_t{c.top_k} * c.expert_ff / 32U);
        rawdots = alloc<float>(std::size_t{c.top_k} * c.latent);
        acc = alloc<float>(c.latent); routed = alloc<float>(h); shared = alloc<float>(h);
        flag = alloc<std::uint32_t>(1); dpos = alloc<std::uint32_t>(4); list_n = alloc<std::uint32_t>(1);
        iota = alloc<std::uint32_t>(context + 1U);  // + 1: the batched prompt's causal list lengths t + 1 read iota + p0 + 1
        erows = alloc<std::uint8_t>(std::size_t{c.engram_heads()} * engram_raw_row_bytes());
        e = alloc<float>(std::size_t{c.engram_heads()} * c.engram_dim); kvout = alloc<float>(5U * h);
        if (last == c.layers) {
            logits_d = alloc<float>(c.vocab);
            logits.resize(c.vocab);
            greedy_bytes = strix::hip_greedy_rows_scratch_bytes(1U, c.vocab);
            greedy_partials = alloc<std::uint8_t>(greedy_bytes);
            void* reply = nullptr;  // host-mapped coherent: the reply is read after the stream drains, no copy
            check(hipHostMalloc(&reply, sizeof(strix::HipGreedyRowsReply), hipHostMallocMapped | hipHostMallocCoherent), "greedy reply");
            greedy_reply = static_cast<strix::HipGreedyRowsReply*>(reply);
            void* mapped_reply = nullptr;
            check(hipHostGetDevicePointer(&mapped_reply, greedy_reply, 0), "greedy reply mapping");
            greedy_device_reply = static_cast<strix::HipGreedyRowsReply*>(mapped_reply);
        }
        if (!vrows_graphs && strix::serve::resolve_forward_graph_opt_in("STRIX_HY4_WIDTH_GRAPHS"))
            vrows_graphs.emplace(2U * std::size_t{last - first} + 1U);
        if (c.layers > 64U) throw std::runtime_error("hy4 hip forward: more than 64 layers (decode staging)");
        void* st = nullptr;
        check(hipHostMalloc(&st, sizeof(Staging), hipHostMallocDefault), "decode staging");
        stage = static_cast<Staging*>(st);
        const std::size_t engram_slot = std::size_t{c.engram_heads()} * engram_raw_row_bytes();
        void* es = nullptr;
        check(hipHostMalloc(&es, std::max<std::size_t>(1U, c.engram_layers.size()) * engram_slot, hipHostMallocDefault), "engram staging");
        engram_stage = static_cast<std::uint8_t*>(es);
        dstatus_all = alloc<std::uint32_t>(8U * c.layers);
        store_epilogue = strix::envcfg::flag("STRIX_HY4_Q8_STORE_EPILOGUE", true);
        attn_group = strix::envcfg::flag("STRIX_HY4_Q8_ATTN_GROUP", true);
        pf_store_epilogue = strix::envcfg::flag("STRIX_HY4_PF_STORE_EPILOGUE", true);
        pf_mha = strix::envcfg::flag("STRIX_HY4_PF_MHA", false);
        pf_a8_producer = strix::envcfg::flag("STRIX_HY4_PF_A8_PRODUCER", true);
        const std::uint32_t launch_rows = rows::cache_rows(rmax, vr.max);  // indexed token ring sized for prompt/verify
        const std::uint32_t swa_rows = std::max<std::uint32_t>(1U, vr.max);  // persistent SWA ring decoupled from rmax (1024 rows)
        state_launch_rows = launch_rows;
        std::vector<std::uint32_t> seq(context + 1U);
        std::iota(seq.begin(), seq.end(), 0U);
        check(hipMemcpy(iota, seq.data(), seq.size() * 4U, hipMemcpyHostToDevice), "iota upload");
        check(hipMemset(flag, 0, 4), "flag clear");
        // caches: the plan's layouts (compact sliding ring / indexed by position)
        latent.assign(c.layers, nullptr);
        latent_rows.assign(c.layers, {});
        for (std::uint32_t l = first; l < last; ++l) {
            const auto k = layer_caches(c, l, context, c.indexed[l] == 0U ? swa_rows : launch_rows);
            latent_rows[l] = k.latent;
            latent[l] = alloc<std::uint16_t>(k.latent_rows * k.latent.width);
            state_regions.push_back({"latent." + std::to_string(l), latent[l], std::size_t{k.latent_rows} * k.latent.width * 2U});
        }
        // indexer caches (token ring + group keys) and the shared scratch of the select stages
        tkeys.assign(c.layers, nullptr);
        gkeys.assign(c.layers, nullptr);
        tk_rows.assign(c.layers, {});
        group_cap = strix::attn::group_indexer::group_cache_slots(preset::indexer, context);
        bool any_indexed = false;
        for (std::uint32_t l = first; l < last; ++l) {
            if (c.indexed[l] == 0U) continue;
            if (c.index_dim != kIdxDim || c.index_heads != kIdxHeads || c.index_ratio != kIdxRatio ||
                c.index_groups != preset::indexer.group_budget)
                throw std::runtime_error("hy4 hip forward: indexer shape outside the model preset");
            const auto k = layer_caches(c, l, context, launch_rows);
            tk_rows[l] = k.token_keys;
            tkeys[l] = alloc<std::uint16_t>(k.token_rows * k.token_keys.width);
            gkeys[l] = alloc<std::uint16_t>(std::size_t{group_cap} * kIdxDim);
            state_regions.push_back({"tkeys." + std::to_string(l), tkeys[l], std::size_t{k.token_rows} * k.token_keys.width * 2U});
            state_regions.push_back({"gkeys." + std::to_string(l), gkeys[l], std::size_t{group_cap} * kIdxDim * 2U});
            any_indexed = true;
        }
        for (const auto& r : state_regions) seq_bytes[r.p] = r.bytes;  // the per-sequence caches a slot repeats
        if (any_indexed) {
            ik = alloc<float>(kIdxDim); pooled = alloc<float>(kIdxDim);
            iq = alloc<float>(std::size_t{kIdxHeads} * kIdxDim); hwraw = alloc<float>(kIdxHeads);
            skeys = alloc<std::uint32_t>(group_cap); hist0 = alloc<std::uint32_t>(256);
            ilist = alloc<std::uint32_t>(kIndexListStride);
        }
        // RoPE tables [context][32] (BF16-valued cos / sin, the oracle's rounding)
        const auto table = [&](float theta, float*& cs, float*& sn) {
            const std::uint32_t pairs = c.qk_rope / 2U;
            std::vector<float> hc(std::size_t{context} * pairs), hs(hc.size());
            strix::ops::rope::build_native_table(theta, pairs, 0U, context, strix::ops::rope::Round::bf16, hc.data(), hs.data());
            cs = alloc<float>(hc.size()); sn = alloc<float>(hs.size());
            check(hipMemcpy(cs, hc.data(), hc.size() * 4U, hipMemcpyHostToDevice), "rope cos upload");
            check(hipMemcpy(sn, hs.data(), hs.size() * 4U, hipMemcpyHostToDevice), "rope sin upload");
        };
        table(c.rope_theta_indexed, cos_idx, sin_idx);
        table(c.rope_theta_sliding, cos_swa, sin_swa);
    }

    // Batched prompt workspaces ([rmax][...]) and the 256-wide attn_k_b images (hy4_hip_plan kKbPadInput).
    [[nodiscard]] bool has_int4_g128_experts() const noexcept {
        bool any = false;
        for (std::uint32_t l = first; l < last; ++l) {
            if (c.dense[l]) continue;
            if (rot_moe_active(l)) return false;
            const auto itg = w.find(blk(l, "ffn_gate_exps.weight"));
            const auto itu = w.find(blk(l, "ffn_up_exps.weight"));
            const auto itd = w.find(blk(l, "ffn_down_exps.weight"));
            if (itg == w.end() || itu == w.end() || itd == w.end()) return false;
            const bool has_w4a4 = w4a4_int4_replaced && l < w4a4_int4_layers.size() && w4a4_int4_layers[l].has_value();
            if (!has_w4a4 && (itg->second.p == nullptr || itu->second.p == nullptr || itd->second.p == nullptr)) return false;
            if (itg->second.type != strix::hy4::kTensorTypeInt4G128 ||
                itu->second.type != strix::hy4::kTensorTypeInt4G128 ||
                itd->second.type != strix::hy4::kTensorTypeInt4G128)
                return false;
            any = true;
        }
        return any;
    }
    void allocate_prompt(bool compact_dots) {
        const std::size_t R = rmax, h = c.hidden, H = 64U, row = c.kv_lora + c.qk_rope, K = c.top_k, I = c.expert_ff, L = c.latent;
        const std::size_t eh = std::size_t{c.engram_heads()} * c.engram_dim;
        const auto layout = prompt_attention_layout(c, first, last, rmax, pf_mha);
        const std::size_t absorbed = R * layout.absorbed_heads;
        pr.x0 = alloc<float>(R * 4U * h); pr.x1 = alloc<float>(R * 4U * h);
        if (first != 0U || last != c.layers) {
            seam = seam_bf16 ? static_cast<void*>(alloc<std::uint16_t>(R * 4U * h))
                             : static_cast<void*>(alloc<float>(R * 4U * h));  // a stage of a layer split
        }
        pr.u = alloc<float>(R * h); pr.xn = alloc<float>(R * h); pr.f = alloc<float>(R * h);
        pr.partial = alloc<float>(std::max(hcc::mix_partial_floats<kSub>(rmax, c.hidden), hcc::mix_partial_floats<kHead>(1, c.hidden)));
        pr.mix = alloc<hcc::MixRow<kSub>>(R);
        pr.codes = alloc<std::int8_t>(layout.a8_bytes);
        pr.deltas = alloc<float>(layout.a8_bytes / 32U);
        pr.sums = alloc<std::int32_t>(layout.a8_bytes / 32U);
        bool all_gate_bf16 = pf_gate_bf16 && (pf_concat == 0 || pf_concat == 2) && pf_store_epilogue && pf_a8_producer && !prompt_q8_f16;
        for (std::uint32_t l = first; all_gate_bf16 && l < last; ++l) {
            const auto gn = blk(l, "attn_gate.weight"), on = blk(l, "attn_output.weight");
            const auto& gw = t(gn);
            const auto& ow = t(on);
            const std::uint32_t hl = c.heads[l];
            all_gate_bf16 = (hl * c.v_head) % 32U == 0U &&
                            rot_dense.count(gn) == 0U && rot_dense.count(on) == 0U &&
                            gw.type == 8U && gw.dims.at(0) == c.hidden && gw.bytes == row_bytes(8U, c.hidden) * hl * c.v_head &&
                            ow.type == 8U;
        }
        if (pf_gate_bf16) pr.gate_bf16 = alloc<std::uint16_t>(R * H * c.v_head);
        if (!all_gate_bf16) pr.gate = alloc<float>(R * H * c.v_head);
        pr.qa = alloc<float>(R * c.q_lora); pr.qv = alloc<float>(R * H * c.qk_head());
        pr.ckv = alloc<float>(R * row);
        if (!pf_a8_producer) pr.ckn = alloc<float>(R * c.kv_lora);
        // pf_store_epilogue: K_b stores the query operand image in its GEMM (no FP32 qfull); the rope tail of query row k
        // is row subrow(k) of pr.qt read as rope-wide rows (cache_rows contract), written by the shared row writer.
        namespace acr = strix::attn::cache_rows;
        q_image = pf_store_epilogue && acr::subrow_ok(c.kv_lora + c.qk_rope, c.qk_rope, c.kv_lora);
        if (absorbed) {
            if (!q_image) pr.qfull = alloc<float>(absorbed * row);
            pr.qt = alloc<std::uint16_t>(absorbed * row);
            pr.olat = alloc<float>(absorbed * c.kv_lora);
        }
        if (absorbed && q_image) {
            std::vector<std::uint32_t> tail(absorbed);
            for (std::size_t k = 0; k < tail.size(); ++k)
                tail[k] = acr::subrow(static_cast<std::uint32_t>(k), c.kv_lora + c.qk_rope, c.qk_rope, c.kv_lora);
            pr.qtail = alloc<std::uint32_t>(tail.size());
            check(hipMemcpy(pr.qtail, tail.data(), tail.size() * 4U, hipMemcpyHostToDevice), "query tail rows upload");
        }
        pr.o = alloc<float>(R * H * c.v_head);
        pr.o_bytes = R * H * c.v_head * sizeof(float);
        const std::size_t ff = std::max<std::size_t>(c.dense_ff, c.shared_ff);
        pr.g = alloc<float>(R * ff); pr.up = alloc<float>(R * ff); pr.act = alloc<float>(R * ff);
        pr.rlog = alloc<float>(R * c.experts); pr.ids = alloc<std::uint32_t>(R * K); pr.rw = alloc<float>(R * K);
        pr.z = alloc<float>(R * L); pr.zb = alloc<std::uint16_t>(R * L);
        pr.mcodes = alloc<std::int8_t>(R * L); pr.mdeltas = alloc<float>(R * L / 32U); pr.msums = alloc<std::int32_t>(R * L / 32U);
        pr.status = alloc<std::uint32_t>(R);
        pr.layer_fault = alloc<std::uint64_t>(c.layers);
        {
            void* fh = nullptr;
            check(hipHostMalloc(&fh, sizeof(std::uint32_t), hipHostMallocDefault), "prompt flag staging");
            pr.flag_host = static_cast<std::uint32_t*>(fh);
            void* lfh = nullptr;
            check(hipHostMalloc(&lfh, std::size_t{c.layers} * sizeof(std::uint64_t), hipHostMallocDefault), "prompt layer fault staging");
            pr.layer_fault_host = static_cast<std::uint64_t*>(lfh);
        }
        status_host.resize(R);
        layer_fault_host.assign(c.layers, 0ULL);
        // Native int4_g128 A8 grouped prefill reads only down_codes/down_deltas/down_sums (zero readers of pr.hout);
        // keep pr.hout only for K-quant / non-int4_g128 layers or STRIX_HY4_INT4_G128_FP32_REF.
        if (!has_int4_g128_experts() || int4_g128_fp32_ref) pr.hout = alloc<float>(R * K * 2U * I);
        pr.dcodes = alloc<std::int8_t>(R * K * I); pr.ddeltas = alloc<float>(R * K * I / 32U); pr.dsums = alloc<std::int32_t>(R * K * I / 32U);
        if (compact_dots) pr.compact_dots = alloc<std::uint16_t>(R * K * L);
        else pr.rawdots = alloc<float>(R * K * L);
        pr.csr = alloc<std::uint8_t>(strix::q51_known_rows::scratch_layout(rmax, c.experts, c.top_k, true).bytes);
        pr.acc = alloc<float>(R * L); pr.routed = alloc<float>(R * h); pr.shared = alloc<float>(R * h);
        if (pf_a8_producer) {
            const auto slot_rows = [&](std::uint32_t width, std::int8_t*& codes, float*& deltas, std::int32_t*& sums) {
                const std::uint32_t pitch = strix::a8_row_pitch(width);
                codes = alloc<std::int8_t>(R * pitch); deltas = alloc<float>(R * pitch / 32U); sums = alloc<std::int32_t>(R * pitch / 32U);
                return strix::ops::a8::Rows{codes, deltas, sums, pitch};
            };
            a8_xn.a8 = slot_rows(c.hidden, pr.xcodes, pr.xdeltas, pr.xsums);
            a8_qa.a8 = slot_rows(c.q_lora, pr.qcodes, pr.qdeltas, pr.qsums);
        }
        pr.ik = alloc<float>(R * kIdxDim); pr.pooled = alloc<float>(R / kIdxRatio * kIdxDim);
        pr.iq = alloc<float>(R * kIdxHeads * kIdxDim); pr.hwraw = alloc<float>(R * kIdxHeads);
        const auto score_rows = skeys_tile ? std::min<std::size_t>(R, skeys_tile) : R;
        pr.skeys = alloc<std::uint32_t>(score_rows * group_cap); pr.hist0 = alloc<std::uint32_t>(score_rows * 256U);
        pr.ilist = alloc<std::uint32_t>(R * kIndexListStride); pr.list_n = alloc<std::uint32_t>(R);
        pr.erows = alloc<std::uint8_t>(R * std::size_t{c.engram_heads()} * engram_raw_row_bytes()); pr.gate_off = alloc<std::uint8_t>(R);
        void* goh = nullptr;
        check(hipHostMalloc(&goh, R, hipHostMallocDefault), "engram gate-off staging");
        pr.gate_off_host = static_cast<std::uint8_t*>(goh);
        pr.e = alloc<float>(R * eh); pr.kvout = alloc<float>(R * 5U * h);
        pr.swa_ring = strix::attn::cache_rows::window_ring(c.window, rmax);
        pr.swa_latent = alloc<std::uint16_t>(std::size_t{pr.swa_ring} * row);
        std::vector<std::uint32_t> slot4(group_cap + 1U);
        for (std::size_t g4 = 0; g4 < slot4.size(); ++g4) slot4[g4] = static_cast<std::uint32_t>(g4 * kIdxRatio);
        pr.iota4 = alloc<std::uint32_t>(slot4.size());
        check(hipMemcpy(pr.iota4, slot4.data(), slot4.size() * 4U, hipMemcpyHostToDevice), "group slot upload");
        // Validate attn_k_b [heads][kv_lora][192] Q8_0 (run directly via the native in % 64 == 0 Q8A8 path; no kb_pad copy).
        const std::size_t kb_row = row_bytes(8U, c.qk_nope);
        for (std::uint32_t l = first; l < last; ++l) {
            const auto& kb = t(blk(l, "attn_k_b.weight"));
            const std::size_t rows = std::size_t{c.heads[l]} * c.kv_lora;
            if (kb.type != 8U || kb.bytes != rows * kb_row)
                throw std::runtime_error("hy4 hip forward: attn_k_b is not Q8_0 [heads][kv_lora][192]");
        }
        if (layout.expanded_rows) allocate_mha(layout.expanded_rows);
        strix::moe_q4k_a8::known_rows::reserve_prefill_pools(((rmax * c.top_k + 9U) / 10U + 7U) / 8U * 8U,  // CSR pool: rows x 10
                                                             c.expert_ff);  // DA16 h image of the K-quant envelope
    }
    // pf_mha buffers. The transposed K_b image is the shared host transform core::q8_0::transpose (one re-quantisation, FAST).
    void allocate_mha(std::size_t max_rows) {
        using MP = SwaMhaPolicy;
        if (c.qk_nope != MP::kNope || c.qk_rope != MP::kRope || c.kv_lora != MP::kLat || c.v_head != MP::kDim || c.window == 0U)
            throw std::runtime_error("hy4 hip forward: STRIX_HY4_PF_MHA outside the expanded-MHA geometry");
        const std::size_t kl = c.kv_lora, H = MP::kHeads, rows = max_rows + kMhaKeyTile;
        mha_k = alloc<std::uint16_t>(rows * H * MP::kNope);
        mha_v = alloc<std::uint16_t>(rows * H * MP::kDim);
        check(hipMemset(mha_k, 0, rows * H * MP::kNope * 2U), "mha k image clear");
        check(hipMemset(mha_v, 0, rows * H * MP::kDim * 2U), "mha v image clear");  // keys past a window's last row read as zero
        kb_t.assign(c.layers, nullptr);
        std::vector<std::uint8_t> host;
        for (std::uint32_t l = first; l < last; ++l) {
            if (c.indexed[l] != 0U) continue;
            if (c.heads[l] != H || latent_rows[l].width != MP::kLat + MP::kRope || latent_rows[l].ring == 0U)
                throw std::runtime_error("hy4 hip forward: STRIX_HY4_PF_MHA sliding layer outside the policy");
            const auto& kb = t(blk(l, "attn_k_b.weight"));
            const auto& vb = t(blk(l, "attn_v_b.weight"));
            if (vb.type != 8U || vb.bytes != row_bytes(8U, kl) * MP::kDim * H) throw std::runtime_error("hy4 hip forward: attn_v_b is not Q8_0");
            host.resize(kb.bytes);
            check(hipMemcpy(host.data(), kb.p, kb.bytes, hipMemcpyDeviceToHost), "k_b download");
            const auto img = strix::core::q8_0::transpose(host.data(), H, kl, MP::kNope);
            auto* p = alloc<std::uint8_t>(img.size());
            check(hipMemcpy(p, img.data(), img.size(), hipMemcpyHostToDevice), "k_b^T image");
            kb_t[l] = p;
        }
    }

    // ---- stages (each one shared entry) ----------------------------------------------------------------------
    void norm(const float* x, const float* weight, unsigned n, float eps, float* y) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(strix::ops::norm::rmsnorm_kernel<NormTraits, 256>), dim3(1), dim3(256), 0, s, x, weight, 0,
                           n, eps, y);
        check(hipGetLastError(), "rmsnorm launch");
    }
    // y = W x (+ bias), stored as the BF16 Linear output (round) or FP32 (router / head).
    void linear(const std::uint8_t* weights, std::uint32_t type, const float* x, std::uint32_t width, std::uint32_t outputs, float* y,
                bool round, const float* bias = nullptr) {
        if (type == 8U && width % 32U == 0U) {  // Q8_0: shared q8_rows direct form
            strix::q8_rows::launch_linear_rows_f32(weights, width, outputs, x, y, 1U, round && store_epilogue, bias, s);
            if (round && !store_epilogue) glu::launch_epilogue<glu::Round::bf16>(y, bias, outputs, outputs, y, s);
            check(hipGetLastError(), "q8 rows launch");
            return;
        }
        HipDenseRowsView v;
        v.x = x;
        v.input = HipActivationStorage::fp32;
        v.weights = weights;
        v.ggml_type = type;
        v.width = width;
        v.outputs = outputs;
        v.out = y;
        launch_hip_dense_rows(v, s);
        if (round) glu::launch_epilogue<glu::Round::bf16>(y, bias, outputs, outputs, y, s);
        check(hipGetLastError(), "linear epilogue launch");
    }
    // STRIX_ROT_LUT_PACK head, dense, and routed MoE stages: uploads G32 (rot-lut4/6) head and dense matrices via
    // shared DevicePack and assembles contiguous per-layer rot-lut325 / rot-lut275 expert banks for walk_a8, releasing
    // replaced incumbent device tensors to avoid double residency.
    void build_rot_lut() {
        namespace fam = strix::weight::rot_lut::family;
        if (!rot_binding || !rot_binding->enabled()) return;
        const bool want_head = rot_binding->consumes(fam::Stage::head) && last == c.layers && w.find("output.weight") != w.end() &&
                               rot_binding->find("output.weight") != nullptr;
        const bool want_dense = rot_binding->consumes(fam::Stage::dense);
        const bool want_moe = rot_binding->consumes(fam::Stage::moe);
        if (!want_head && !want_dense && !want_moe) return;

        if (want_head || want_dense) {
            rot_pack = strix::hip_rot_lut::family::DevicePack::upload(*rot_binding);
            std::uint32_t max_cols = 0U;
            if (want_head) {
                rot_head = rot_pack.view("output.weight");
                if (rot_head.rows != c.vocab || rot_head.columns != c.hidden || c.hidden % 256U != 0U)
                    throw std::runtime_error("hy4 hip forward: rot-lut head matrix is not [vocab][hidden] of this pack");
                max_cols = std::max(max_cols, c.hidden);
                if (!nx.on) {
                    auto& ow = w.at("output.weight");
                    free_device(ow.p);
                    ow.p = nullptr;
                }
            }
            if (want_dense) {
                for (const auto& entry : rot_pack.entries()) {
                    if (entry.stage != fam::Stage::dense) continue;
                    const auto it = w.find(entry.tensor);
                    if (it == w.end()) continue;  // another rank's layer in pipeline split
                    const auto view = entry.matrix.view();
                    if (view.rows == 0U || view.columns == 0U || view.columns % 256U != 0U)
                        throw std::runtime_error("hy4 hip forward: rot-lut dense matrix " + entry.tensor + " width not multiple of 256");
                    if (it->second.dims.size() != 2U || it->second.dims[0] != view.columns || it->second.dims[1] != view.rows)
                        throw std::runtime_error("hy4 hip forward: rot-lut dense matrix " + entry.tensor + " shape mismatch");
                    rot_dense.emplace(entry.tensor, view);
                    max_cols = std::max(max_cols, view.columns);
                }
            }
            if (max_cols != 0U) {
                rot_cols = max_cols;
                rot_rows = std::min<std::uint32_t>(std::max<std::uint32_t>(1U, std::max(vr.max, rmax)),
                                                   strix::hip_rot_lut::kMaxRowsInteger);
                rot_scratch.codes = alloc<std::uint32_t>(strix::hip_rot_lut::a8_code_words(rot_rows, rot_cols));
                rot_scratch.scales = alloc<float>(strix::hip_rot_lut::a8_scales(rot_rows, rot_cols));
            }
            if (rot_head.rows != 0U) {
                report.queue_line += "decode head rot-lut identity=" + rot_pack.tag() + " rows=" + std::to_string(rot_head.rows) +
                                     " bits=" + std::to_string(rot_head.bits) + " device_GiB=" +
                                     std::to_string(static_cast<double>(rot_pack.device_bytes()) / 1073741824.0) + "\n";
            }
            if (!rot_dense.empty()) {
                report.queue_line += "dense rot-lut identity=" + rot_pack.tag() + " matrices=" + std::to_string(rot_dense.size()) + "\n";
            }
        }

        if (want_moe && c.experts <= 512U && c.latent % 64U == 0U && c.expert_ff % 64U == 0U) {
            const std::size_t per_layer = std::size_t{c.experts} * 3U;
            std::vector<std::vector<const fam::BoundMatrix*>> found(c.layers);
            std::vector<std::size_t> count(c.layers, 0U);
            std::vector<unsigned> layer_bits(c.layers, 0U);
            std::vector<bool> bad(c.layers, false);
            for (const auto& m : rot_binding->matrices) {
                if (m.stage != fam::Stage::moe || !m.is_pair()) continue;
                const auto parsed = strix::hy4::parse_hy4_routed_entry(m.tensor_name());
                if (!parsed || parsed->layer >= c.layers || parsed->layer < first || parsed->layer >= last) continue;
                if (dense_of(parsed->layer) || parsed->expert >= c.experts) {
                    bad[parsed->layer] = true;
                    continue;
                }
                const bool wide = parsed->matrix != 2U;
                const std::uint32_t want_r = wide ? c.expert_ff : c.latent;
                const std::uint32_t want_c = wide ? c.latent : c.expert_ff;
                if (m.bits != strix::weight::rot_lut::kPairBits && m.bits != strix::weight::rot_lut::kPair275Bits) {
                    throw std::runtime_error("hy4 rot-lut: unsupported routed pair width " + std::to_string(m.bits) +
                                             " (only 325 and 275 are implemented)");
                }
                const bool shape_ok = m.bits == strix::weight::rot_lut::kPairBits
                    ? (m.tiles325.shape.rows == want_r && m.tiles325.shape.columns == want_c)
                    : (m.tiles275.shape.rows == want_r && m.tiles275.shape.columns == want_c);
                if (!shape_ok || (layer_bits[parsed->layer] != 0U && layer_bits[parsed->layer] != m.bits)) {
                    bad[parsed->layer] = true;
                    continue;
                }
                if (found[parsed->layer].empty()) found[parsed->layer].assign(per_layer, nullptr);
                auto& slot = found[parsed->layer][std::size_t{parsed->expert} * 3U + parsed->matrix];
                if (slot == nullptr) ++count[parsed->layer];
                slot = &m;
                layer_bits[parsed->layer] = m.bits;
            }
            rot_moe_layers.resize(c.layers);
            std::uint32_t replaced_layers = 0U;
            std::uint64_t bank_total_bytes = 0U;
            for (std::uint32_t l = first; l < last; ++l) {
                if (bad[l] || count[l] != per_layer || layer_bits[l] == 0U) continue;
                const unsigned bits = layer_bits[l];
                const auto upload_bank = [&](unsigned matrix_kind) -> std::uint8_t* {
                    const bool wide = matrix_kind != 2U;
                    const std::uint32_t rows = wide ? c.expert_ff : c.latent;
                    const std::uint32_t cols = wide ? c.latent : c.expert_ff;
                    std::size_t total = 0U;
                    std::vector<std::uint8_t> host;
                    if (bits == strix::weight::rot_lut::kPairBits) {
                        const strix::core::rot_lut325::Shape bank{rows, cols, c.experts};
                        total = static_cast<std::size_t>(bank.bytes());
                        host.resize(total);
                        const std::size_t per_expert = static_cast<std::size_t>(strix::core::rot_lut325::Shape{rows, cols, 1U}.bytes());
                        for (std::uint32_t exp_idx = 0U; exp_idx < c.experts; ++exp_idx) {
                            const auto* entry = found[l][std::size_t{exp_idx} * 3U + matrix_kind];
                            std::copy(entry->tiles325.tiles.begin(), entry->tiles325.tiles.end(),
                                      host.begin() + static_cast<std::ptrdiff_t>(std::size_t{exp_idx} * per_expert));
                        }
                    } else {
                        const strix::core::rot_lut275::Shape bank{rows, cols, c.experts};
                        total = static_cast<std::size_t>(bank.bytes());
                        host.resize(total);
                        const std::size_t per_expert = static_cast<std::size_t>(strix::core::rot_lut275::Shape{rows, cols, 1U}.bytes());
                        for (std::uint32_t exp_idx = 0U; exp_idx < c.experts; ++exp_idx) {
                            const auto* entry = found[l][std::size_t{exp_idx} * 3U + matrix_kind];
                            std::copy(entry->tiles275.tiles.begin(), entry->tiles275.tiles.end(),
                                      host.begin() + static_cast<std::ptrdiff_t>(std::size_t{exp_idx} * per_expert));
                        }
                    }
                    auto* dev_ptr = alloc<std::uint8_t>(total);
                    check(hipMemcpy(dev_ptr, host.data(), total, hipMemcpyHostToDevice), "rot-lut moe bank upload");
                    bank_total_bytes += total;
                    return dev_ptr;
                };
                rot_moe_layers[l].bits = bits;
                rot_moe_layers[l].gate = upload_bank(0U);
                rot_moe_layers[l].up = upload_bank(1U);
                rot_moe_layers[l].down = upload_bank(2U);
                for (const char* suffix : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
                    const auto it = w.find(blk(l, suffix));
                    if (it != w.end() && it->second.p != nullptr) {
                        free_device(it->second.p);
                        it->second.p = nullptr;
                    }
                }
                ++replaced_layers;
            }
            if (replaced_layers != 0U) {
                const std::uint32_t tile_cap = std::max<std::uint32_t>(
                    std::max<std::uint32_t>(1U, vr.max), rmax ? std::min<std::uint32_t>(rmax, 256U) : 1U);
                const std::size_t pairs = std::size_t{tile_cap} * c.top_k;
                const std::size_t groups_cap = std::min(pairs, std::size_t{c.experts} + pairs / strix::core::rot_lut325::kWmmaChunk) + 1U;
                rot_moe.cap_rows = tile_cap;
                rot_moe.x_codes = alloc<std::int8_t>(std::size_t{tile_cap} * c.latent);
                rot_moe.x_steps = alloc<float>(std::size_t{tile_cap} * c.latent / strix::core::rot_lut325::kGroup);
                rot_moe.act = alloc<float>(pairs * c.expert_ff);
                rot_moe.a_codes = alloc<std::int8_t>(pairs * c.expert_ff);
                rot_moe.a_steps = alloc<float>(pairs * c.expert_ff / strix::core::rot_lut325::kGroup);
                rot_moe.pair_out = alloc<float>(pairs * c.latent);
                if (rmax != 0U) rot_moe.raw_tile = alloc<float>(pairs * c.latent);
                rot_moe.plan_count = alloc<std::uint32_t>(1U);
                rot_moe.plan_experts = alloc<std::uint32_t>(groups_cap);
                rot_moe.plan_begins = alloc<std::uint32_t>(groups_cap + 1U);
                rot_moe.plan_rows = alloc<std::uint32_t>(pairs);
                rot_moe.plan_inverse = alloc<std::uint32_t>(pairs);
                report.queue_line += "moe rot-lut identity=" + rot_binding->summary.tag +
                                     " layers=" + std::to_string(replaced_layers) + " device_GiB=" +
                                     std::to_string(static_cast<double>(bank_total_bytes) / 1073741824.0) + "\n";
            }
        }
    }
    [[nodiscard]] bool rot_moe_active(std::uint32_t l) const noexcept {
        return l < rot_moe_layers.size() && rot_moe_layers[l].bits != 0U;
    }
    // Evaluate R rows of routed experts for layer l via shared walk_a8 (rot-lut325 or rot-lut275, occ=16, 0 B scratch).
    // Writes slot-ordered raw expert outputs into raw_out [R][top_k][latent].
    void experts_rot_lut(std::uint32_t l, std::uint32_t R, const float* z_in, const std::uint32_t* ids_in, float* raw_out) {
        namespace pair325 = strix::core::rot_lut325;
        namespace pair275 = strix::core::rot_lut275;
        namespace gpu325 = strix::hip_rot_lut325;
        namespace gpu275 = strix::hip_rot_lut275;
        namespace compact = strix::moe_core::expert_batch_decode;
        const auto& layer = rot_moe_layers[l];
        const std::uint32_t K = c.top_k, I = c.expert_ff, L = c.latent, E = c.experts;
        const bool clamped = std::isfinite(c.swiglu_limit);
        for (std::uint32_t row0 = 0U; row0 < R; row0 += rot_moe.cap_rows) {
            const std::uint32_t tile_r = std::min(rot_moe.cap_rows, R - row0);
            const std::uint32_t P = tile_r * K;
            const std::size_t x_codes = std::size_t{tile_r} * L;
            const std::size_t a_codes = std::size_t{P} * I;
            const std::size_t out_floats = std::size_t{P} * L;
            const float* const z_tile = z_in + std::size_t{row0} * L;
            const std::uint32_t* const ids_tile = ids_in + std::size_t{row0} * K;
            float* const raw_tile = raw_out + std::size_t{row0} * K * L;
            check(gpu325::stage_a8({tile_r, L, {z_tile, x_codes}, {rot_moe.x_codes, x_codes},
                                    {rot_moe.x_steps, x_codes / pair325::kGroup}}, s),
                  "rot-lut moe input stage");
            const bool use_wmma = tile_r >= 16U;
            const std::uint32_t chunk = tile_r == 1U ? 1U : (use_wmma ? pair325::kWmmaChunk : 4U);
            const std::uint32_t max_groups =
                tile_r == 1U ? P : (use_wmma ? std::min(P, E + P / pair325::kWmmaChunk) : std::min(P, E));
            if (tile_r > 1U) {
                const compact::CompactRoutes routes{ids_tile, nullptr, P, K, 0U, E};
                const compact::CompactOutput plan{rot_moe.plan_count, rot_moe.plan_experts, rot_moe.plan_begins,
                                                  rot_moe.plan_rows, nullptr, rot_moe.plan_inverse, nullptr, nullptr,
                                                  0U, use_wmma ? pair325::kWmmaChunk : 0U, false};
                check(compact::enqueue_compact<512U, 512U>(routes, plan, s), "rot-lut moe compact plan");
            }
            const pair325::PairList wide_pairs = tile_r == 1U
                ? pair325::PairList{nullptr, ids_tile, nullptr, nullptr, P, P, false}
                : pair325::PairList{rot_moe.plan_count, rot_moe.plan_experts, rot_moe.plan_begins, rot_moe.plan_rows, max_groups, P, false};
            const pair325::PairList down_pairs = tile_r == 1U
                ? pair325::PairList{nullptr, ids_tile, nullptr, nullptr, P, P, true}
                : pair325::PairList{rot_moe.plan_count, rot_moe.plan_experts, rot_moe.plan_begins, nullptr, max_groups, P, true};
            float* const down_dst = tile_r == 1U ? raw_tile : rot_moe.pair_out;
            if (layer.bits == strix::weight::rot_lut::kPairBits) {
                const pair325::Shape wide{I, L, E}, down{L, I, E};
                const pair325::WalkA8Launch gate_up{wide, {{layer.gate, wide.bytes()}, {layer.up, wide.bytes()}}, tile_r,
                                                    {rot_moe.x_codes, x_codes}, {rot_moe.x_steps, x_codes / pair325::kGroup},
                                                    {rot_moe.act, a_codes}, wide_pairs, chunk};
                check(clamped ? gpu325::swiglu_clamped_a8(gate_up, c.swiglu_limit, s) : gpu325::swiglu_a8(gate_up, s),
                      "rot-lut325 moe gate/up walk");
                check(gpu325::stage_a8({P, I, {rot_moe.act, a_codes}, {rot_moe.a_codes, a_codes},
                                        {rot_moe.a_steps, a_codes / pair325::kGroup}}, s),
                      "rot-lut325 moe act stage");
                check(gpu325::project_a8({down, {{layer.down, down.bytes()}, {}}, P,
                                          {rot_moe.a_codes, a_codes}, {rot_moe.a_steps, a_codes / pair325::kGroup},
                                          {down_dst, out_floats}, down_pairs, chunk}, s),
                      "rot-lut325 moe down walk");
            } else {
                const pair275::Shape wide{I, L, E}, down{L, I, E};
                const pair275::WalkA8Launch gate_up{wide, {{layer.gate, wide.bytes()}, {layer.up, wide.bytes()}}, tile_r,
                                                    {rot_moe.x_codes, x_codes}, {rot_moe.x_steps, x_codes / pair275::kGroup},
                                                    {rot_moe.act, a_codes}, wide_pairs, chunk};
                check(clamped ? gpu275::swiglu_clamped_a8(gate_up, c.swiglu_limit, s) : gpu275::swiglu_a8(gate_up, s),
                      "rot-lut275 moe gate/up walk");
                check(gpu325::stage_a8({P, I, {rot_moe.act, a_codes}, {rot_moe.a_codes, a_codes},
                                        {rot_moe.a_steps, a_codes / pair275::kGroup}}, s),
                      "rot-lut275 moe act stage");
                check(gpu275::project_a8({down, {{layer.down, down.bytes()}, {}}, P,
                                          {rot_moe.a_codes, a_codes}, {rot_moe.a_steps, a_codes / pair275::kGroup},
                                          {down_dst, out_floats}, down_pairs, chunk}, s),
                      "rot-lut275 moe down walk");
            }
            if (tile_r > 1U) {
                strix::core::enqueue_gather_rows_by_inverse_f32(rot_moe.pair_out, rot_moe.plan_inverse, P, L, raw_tile, s);
                check(hipGetLastError(), "rot-lut moe pair gather");
            }
        }
    }
    // Evaluate R input rows of a bound rot-lut head or dense projection: y[R][outputs] (tight rows).
    // Returns false when `name` is not bound in rot_head / rot_dense.
    bool rot_linear_rows(const std::string& name, const float* x, std::uint32_t width, std::uint32_t outputs, std::uint32_t R,
                         float* y, bool round, const float* bias) {
        strix::hip_rot_lut::MatrixView view{};
        if (rot_head.rows != 0U && name == "output.weight") {
            view = rot_head;
        } else if (!rot_dense.empty()) {
            const auto it = rot_dense.find(name);
            if (it != rot_dense.end()) view = it->second;
        }
        if (view.rows == 0U) return false;
        if (width != view.columns || outputs != view.rows || R == 0U || rot_rows == 0U || width > rot_cols)
            throw std::runtime_error("hy4 hip forward: rot-lut matrix " + name + " outside its contract");
        for (std::uint32_t first_row = 0U; first_row < R;) {
            const std::uint32_t take = std::min(R - first_row, rot_rows);
            check(strix::hip_rot_lut::family::project_rows(
                      view, x + std::size_t{first_row} * width, take, rot_scratch,
                      y + std::size_t{first_row} * outputs, s),
                  "rot-lut linear");
            first_row += take;
        }
        if (round || bias != nullptr) {
            glu::launch_epilogue<glu::Round::bf16>(y, bias, outputs, std::size_t{R} * outputs, y, s);
            check(hipGetLastError(), "rot-lut linear epilogue");
        }
        return true;
    }
    // FAST weights.head.q8_0@1: transcode BF16 output.weight to Q8_0 once at load and immediately free the 742 MB BF16
    // source so no duplicate output.weight buffer remains resident in UMA.
    void build_head_q8() {
        if (rot_head.rows != 0U) return;  // the rot-lut head replaces the decode head: no Q8_0 copy is made
        if (!head_q8_on || w.find("output.weight") == w.end()) return;
        const auto tw = t("output.weight");
        if (tw.type == 8U) {
            head_q8 = tw.p;
            return;
        }
        if (tw.type != 30U || tw.dims.size() != 2U || tw.dims[0] % 32U) throw std::runtime_error("hy4 head q8: BF16 [K % 32] head");
        const auto K = static_cast<std::uint32_t>(tw.dims[0]), N = static_cast<std::uint32_t>(tw.dims[1]);
        const std::size_t bytes = row_bytes(8U, K) * N;
        auto* d = alloc<std::uint8_t>(bytes);
        check(strix::core::convert_bf16_q8_0(reinterpret_cast<const std::uint16_t*>(tw.p), static_cast<int>(K), static_cast<int>(N), d, s),
              "head q8 convert");
        check(hipStreamSynchronize(s), "head q8 convert sync");
        head_q8 = d;
        w["output.weight"] = Tensor{d, 8U, tw.dims, bytes};
        const bool freed = free_device(tw.p);
        report.queue_line += "decode head weights.head.q8_0@1 source_GiB=" + std::to_string(static_cast<double>(tw.bytes) / 1073741824.0) +
                             " copy_GiB=" + std::to_string(static_cast<double>(bytes) / 1073741824.0) +
                             " freed_source=" + (freed ? "1" : "0") +
                             " input=f32 sites=prompt_last,step,verify,shared_draft_head\n";
    }
    void build_screened_head() {
        screened_head.reset();
        if (!screened_head_on || last != c.layers || rot_head.rows != 0U || tp.ep2_loaded_rank >= 0 ||
            w.find("output.weight") == w.end())
            return;
        if (!strix::core::screened_head_plan::enabled()) return;
        const auto& tw = t("output.weight");
        if ((tw.type != 8U && tw.type != 30U) || tw.dims.size() != 2U || tw.dims[0] != c.hidden || tw.dims[1] != c.vocab)
            return;
        if (iu4.sources.count(tw.p) != 0U || q6.sources.count(tw.p) != 0U) return;

        std::size_t dev_free = 0U, dev_total = 0U;
        const bool dev_ok = (hipMemGetInfo(&dev_free, &dev_total) == hipSuccess);
        if (!dev_ok) (void)hipGetLastError();
        const std::uint64_t est_plane_bytes = (tw.type == 30U)
            ? (std::uint64_t{c.vocab} * c.hidden * 2ULL)
            : ((std::uint64_t{c.vocab} * c.hidden) / 2ULL);
        const unsigned max_lanes =
            (verify_screened_head_on && vr.max > 1U)
                ? std::min<unsigned>(vr.max, kVerifyScreenedMaxRows)
                : 1U;
        const std::uint64_t est_scratch_bytes = static_cast<std::uint64_t>(
            max_lanes == 1U
                ? strix::core::screened_head_plan::scratch_layout(
                      c.vocab, strix::core::hip_screened_head::ResidentScreen::kCapacity).bytes
                : strix::core::screened_head_plan::lanes_layout(
                      c.vocab, strix::core::hip_screened_head::ResidentScreen::kCapacity, max_lanes).bytes);
        constexpr std::uint64_t kMinVramHeadroomBytes = 1ULL << 30U;
        if (dev_ok && static_cast<std::uint64_t>(dev_free) < est_plane_bytes + est_scratch_bytes + kMinVramHeadroomBytes) {
            report.queue_line += "decode head screened_lm_head=off reason=insufficient_vram\n";
            return;
        }

        try {
            std::unique_ptr<strix::core::hip_screened_head::ResidentScreen> screen;
            const char* fmt_tag = "q8_0";
            if (tw.type == 8U) {
                const std::size_t q8_stride = row_bytes(8U, c.hidden);
                screen = std::make_unique<strix::core::hip_screened_head::ResidentScreen>(
                    tw.p, q8_stride, c.vocab, c.hidden, 0.0F, s,
                    strix::core::screened_head_plan::kQ8PlaneBits, max_lanes,
                    strix::core::tiered_head::Order::dense16);
            } else {
                fmt_tag = "bf16";
                screen = std::make_unique<strix::core::hip_screened_head::ResidentScreen>(
                    reinterpret_cast<const std::uint16_t*>(tw.p), c.vocab, c.hidden, 0.0F, s,
                    strix::core::screened_head_plan::plane_bits(), max_lanes);
            }
            if (screen && screen->usable()) {
                report.queue_line += std::string("decode head screened_lm_head=") + fmt_tag + " bits=" +
                                     std::to_string(screen->plane_bits()) +
                                     " lanes=" + std::to_string(screen->max_lanes()) +
                                     " device_MiB=" +
                                     std::to_string(static_cast<double>(screen->device_bytes()) / 1048576.0) + "\n";
                screened_head = std::move(screen);
            }
        } catch (const std::exception& e) {
            screened_head.reset();
            (void)hipGetLastError();
            report.queue_line += std::string("decode head screened_lm_head=off reason=") + e.what() + "\n";
        }
    }
    // Drafter-only compaction of blk.<layers> (blk.42) MTP routed experts: existing Q4_K_M packs ship blk.42 experts
    // unquantized in BF16 (6.97 GiB). Transcode BF16 -> Q8_0 (~3.71 GiB) at load and free the BF16 source immediately.
    // Pre-quantized checkpoints (Q4_K/Q6_K/Q8_0) are left untouched. Q4_0 is rejected because HIP dense rows only
    // supports F32/F16/BF16/Q8_0 weights. Target tokens are unaffected (MTP is strictly a drafter verified by the target).
    // Governed switch: STRIX_HY4_MTP_COMPACT.
    void compact_nextn_experts() {
        if (!nx.on) return;
        const char* raw = strix::envcfg::text("STRIX_HY4_MTP_COMPACT");
        const std::string_view mode = (raw != nullptr && *raw != '\0') ? std::string_view(raw) : std::string_view("q8_0");
        if (mode == "off" || mode == "0" || mode == "bf16") return;
        if (mode == "q4_0" || mode == "q4")
            throw std::invalid_argument(
                "STRIX_HY4_MTP_COMPACT=q4_0 is unsupported (HIP dense rows supports BF16 and Q8_0 only; use q8_0 or off)");
        const std::uint32_t dst_type = (mode == "q8_0" || mode == "q8" || mode == "1") ? 8U : 0U;
        if (dst_type == 0U)
            throw std::invalid_argument("STRIX_HY4_MTP_COMPACT expects q8_0 or off, got: " + std::string(mode));
        const std::uint32_t L = c.layers;
        std::uint64_t src_bytes = 0, dst_bytes = 0;
        std::size_t converted = 0;
        for (const char* suffix : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
            const std::string name = blk(L, suffix);
            const auto it = w.find(name);
            if (it == w.end() || it->second.type != kTypeBf16 || it->second.dims.size() != 3U) continue;
            const auto tw = it->second;
            const auto K = static_cast<std::uint32_t>(tw.dims[0]);
            const auto rows_total = static_cast<std::uint64_t>(tw.dims[1]) * tw.dims[2];
            if (K % 32U != 0U || rows_total > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) continue;
            const std::size_t out_bytes = row_bytes(dst_type, K) * rows_total;
            auto* d = alloc<std::uint8_t>(out_bytes);
            check(strix::core::convert_bf16_q8_0(reinterpret_cast<const std::uint16_t*>(tw.p),
                                                 static_cast<int>(K), static_cast<int>(rows_total), d, s),
                  "mtp compact q8_0 convert");
            check(hipStreamSynchronize(s), "mtp compact sync");
            it->second = Tensor{d, dst_type, tw.dims, out_bytes};
            (void)free_device(tw.p);
            src_bytes += tw.bytes;
            dst_bytes += out_bytes;
            ++converted;
        }
        if (converted != 0U) {
            report.queue_line += "mtp blk." + std::to_string(L) + " compact=" + std::string(mode) +
                                 " tensors=" + std::to_string(converted) +
                                 " saved_GiB=" + std::to_string(static_cast<double>(src_bytes - dst_bytes) / 1073741824.0) + "\n";
        }
    }
    // pf_router_wmma: one FP16 image per FP32/BF16 router of this rank (shared moe_core::router_f16_wmma::convert_weights, RNE).
    // A router that is not FP32 or BF16 [hidden][experts] keeps the exact rows path, by name.
    // A matrix with a weight whose FP16 image overflows is declined too (contract load guard): its layer keeps the exact path.
    void build_router_wmma() {
        namespace rw = strix::moe_core::router_f16_wmma;
        if (!pf_router_wmma || rmax == 0U) return;
        std::size_t declined = 0, bytes = 0;
        auto* overflow = alloc<unsigned>(1U);
        for (const auto& [name, tw] : w) {
            if (!name.ends_with(".ffn_gate_inp.weight")) continue;
            if ((tw.type != 0U && tw.type != kTypeBf16) || tw.dims.size() != 2U || tw.dims[0] != c.hidden || tw.dims[1] != c.experts ||
                !rw::supported(rmax, c.hidden, c.experts)) {
                ++declined;
                continue;
            }
            const std::size_t n = std::size_t{c.hidden} * c.experts;
            auto* d = alloc<std::uint16_t>(n);
            check(hipMemsetAsync(overflow, 0, sizeof(unsigned), s), "router f16 overflow clear");
            if (tw.type == kTypeBf16)
                rw::hip::convert_weights(reinterpret_cast<const std::uint16_t*>(tw.p), d, n, overflow, s);
            else
                rw::hip::convert_weights(tw.f(), d, n, overflow, s);
            check(hipGetLastError(), "router f16 convert launch");
            unsigned overflowed = 0;
            check(hipMemcpyAsync(&overflowed, overflow, sizeof(unsigned), hipMemcpyDeviceToHost, s), "router f16 overflow read");
            check(hipStreamSynchronize(s), "router f16 convert sync");
            if (overflowed != 0U) {
                ++declined;
                continue;
            }
            router_w16.emplace(name, d);
            bytes += n * 2U;
        }
        router_flags = alloc<unsigned>(rmax);
        check(hipMemsetAsync(router_flags, 0, std::size_t{rmax} * sizeof(unsigned), s), "router flags clear");
        check(hipStreamSynchronize(s), "router flags sync");
        report.queue_line += std::string("prompt router ") + rw::kIdentity + " layers=" + std::to_string(router_w16.size()) +
                             " declined=" + std::to_string(declined) + " copy_MiB=" + std::to_string(bytes >> 20U) + "\n";
    }
    // The router logits of a prompt window on WMMA (pf_router_wmma FP16 image, or pf_router_bf16_hilo 2-term BF16 ColsHiLo);
    // false: the exact dense rows path runs.
    bool router_rows_wmma(const std::string& name, std::uint32_t R, float* y) {
        const auto it = router_w16.find(name);
        if (it != router_w16.end()) {
            a8_drop(y);
            const auto& tw = t(name);
            if (tw.type == kTypeBf16)
                strix::moe_core::router_f16_wmma::hip::logits(pr.xn, it->second, reinterpret_cast<const std::uint16_t*>(tw.p), y, R, c.hidden, c.experts, router_flags, s);
            else
                strix::moe_core::router_f16_wmma::hip::logits(pr.xn, it->second, tw.f(), y, R, c.hidden, c.experts, router_flags, s);
            return true;
        }
        if (pf_router_bf16_hilo && R > 16U) {
            const auto& tw = t(name);
            if (tw.type == kTypeBf16 &&
                tw.dims.size() == 2U && tw.dims[0] == c.hidden && tw.dims[1] == c.experts &&
                tw.bytes == std::size_t{c.hidden} * c.experts * 2U &&
                strix::moe_core::router_bf16_hilo_wmma::hip::supported(R, c.hidden, c.experts)) {
                a8_drop(y);
                // pr.xn is BF16-rounded by NormTraits (OutputForm::bf16_double): lo == 0 identically -> 1-pass BF16 WMMA.
                strix::moe_core::router_bf16_hilo_wmma::hip::logits<true>(
                    pr.xn, reinterpret_cast<const std::uint16_t*>(tw.p), y, R, c.hidden, c.experts, s);
                return true;
            }
        }
        return false;
    }
    void build_iu4() {
        namespace hp = strix::hy4::profile;
        const char* tap = strix::envcfg::text("STRIX_IU4_TAP_DIR");
        const bool tapping = tap != nullptr && *tap != '\0';
        if (iu4_set.empty() && !tapping) return;
        std::string set = iu4_set;
        if (set.empty())  // capture without the lever: the TURBO classes
            for (const auto& lever : hp::table)
                if (std::string_view(lever.name) == "decode_iu4") set = lever.value[static_cast<unsigned>(strix::profile::Name::turbo)];
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::unique_ptr<strix::lowbit_iu4::ConvertedPack>> packs;
        std::string pack_names;
        if (!tapping) {
            if (source_kind == strix::hy4::TensorSourceKind::pack_checkpoint) {
                const bool any_admitted = std::ranges::any_of(w, [&](const auto& kv) {
                    return kv.second.type == 8U && hp::set_admits(set, hp::decode_iu4_class(kv.first));
                });
                if (!any_admitted)
                    throw std::invalid_argument("hy4 decode_iu4: no Q8_0 matrix of the classes " + set);
                const auto path = hp::decode_iu4_pack(part_paths.at(0).string());
                if (!std::filesystem::exists(path))
                    throw std::invalid_argument(
                        "hy4 decode_iu4: no calibrated pack " + path +
                        " (offline strix-lowbit-calib-pack required; HF safetensors checkpoints have no calibrated IU4 pack yet)");
                throw std::invalid_argument(
                    "hy4 decode_iu4: calibrated pack " + path +
                    " cannot be bound to an HF safetensors checkpoint yet (LowbitPack currently verifies single-file GGUF digests)");
            }
            for (const auto& part : part_paths) {
                // A part that holds no admitted Q8_0 matrix of this rank needs no pack (Hy4: the attention lives in part 1).
                const auto info = gguf::read_file(part);
                if (std::ranges::none_of(info.tensors, [&](const auto& ti) {
                        return ti.ggml_type == 8U && wanted(ti.name) && hp::set_admits(set, hp::decode_iu4_class(ti.name));
                    }))
                    continue;
                const auto path = hp::decode_iu4_pack(part.string());
                if (!std::filesystem::exists(path))
                    throw std::invalid_argument("hy4 decode_iu4: no calibrated pack " + path + " (strix-lowbit-calib-pack of that part)");
                packs.push_back(strix::lowbit_iu4::open_converted_pack(path, part.string()));
                static constexpr char hex[] = "0123456789abcdef";
                std::string id;
                for (std::size_t i = 0; i < 8U; ++i) {
                    id += hex[packs.back()->pack.identity().bytes[i] >> 4U];
                    id += hex[packs.back()->pack.identity().bytes[i] & 15U];
                }
                pack_names += " pack=" + std::filesystem::path(path).filename().string() + ":" + id;
            }
        } else
            strix::q6p::iu4::tap_open(tap);
        int device = 0;
        check(hipGetDevice(&device), "iu4 device");
        std::vector<std::uint8_t> host;
        std::uint64_t copy_bytes = 0, source_bytes = 0, kept = 0, other = 0;
        for (const auto& [name, tw] : w) {
            if (!hp::set_admits(set, hp::decode_iu4_class(name))) continue;
            if (tw.type != 8U) {  // another format (this pack's next-token block): not a q8_rows site, keeps its own path
                ++other;
                continue;
            }
            if (tw.dims.size() != 2U) throw std::invalid_argument("hy4 decode_iu4: " + name + " is not a matrix");
            const auto K = static_cast<std::uint32_t>(tw.dims[0]), N = static_cast<std::uint32_t>(tw.dims[1]);
            if (K % 128U != 0U || !strix::core::iu4_rows::supports_groups(K / 64U))
                throw std::invalid_argument("hy4 decode_iu4: no IU4 rows plan for " + name + " (K " + std::to_string(K) + ")");
            if (!tapping) {
                bool held = false;
                for (const auto& pack : packs)
                    if ((held = strix::lowbit_iu4::converted_copy(*pack, name, N, K, host))) break;
                if (!held) {  // mixed widths: a tensor the packs do not hold keeps its Q8_0 rows
                    ++kept;
                    continue;
                }
            }
            const auto bytes = strix::core::onfly::copy_bytes(N, K);
            void* d = nullptr;
            check(hipMalloc(&d, bytes), "iu4 copy allocation");
            auto lease = strix::lowbit_iu4::device_copy_backing(d, device);
            auto* base = static_cast<std::uint8_t*>(d);
            if (tapping)  // names only: the tapped run computes with Q8_0
                check(strix::core::convert_q8_0_iu4(tw.p, static_cast<int>(K), static_cast<int>(N), base,
                                                    reinterpret_cast<std::uint16_t*>(base + strix::core::onfly::packed_bytes(
                                                                                                strix::core::onfly::padded_outputs(N), K)),
                                                    s, strix::core::iu4_scale_rule_fast_full),
                      "iu4 tap copy");
            else
                check(hipMemcpy(base, host.data(), bytes, hipMemcpyHostToDevice), "iu4 copy upload");
            strix::q6p::iu4::register_tensor(tw.p, {base, N, K, lease});
            if (tapping) static_cast<void>(strix::q6p::iu4::tap_name(tw.p, name, N, K));
            iu4.copies.emplace_back(tw.p, std::move(lease));
            iu4.sources.insert(tw.p);
            copy_bytes += bytes;
            source_bytes += tw.bytes;
        }
        check(hipStreamSynchronize(s), "iu4 copies");
        if (!tapping && iu4.copies.empty())
            throw std::invalid_argument("hy4 decode_iu4: the packs hold none of the classes " + set);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        report.queue_line += "decode iu4 set=" + set + (tapping ? std::string(" source=tap (Q8_0 arithmetic)") : pack_names) +
                             " tensors=" + std::to_string(iu4.copies.size()) + " kept_q8=" + std::to_string(kept) + " other_format=" + std::to_string(other) + " source_GiB=" +
                             std::to_string(static_cast<double>(source_bytes) / 1073741824.0) + " copy_GiB=" +
                             std::to_string(static_cast<double>(copy_bytes) / 1073741824.0) + " s=" + std::to_string(sec) + "\n";
    }
    // Resident step tables of the streamed W4A4 layers (host build under the policy's weight rule, ggml_dequant rows of the
    // stored experts copied from the device one expert at a time), the stream sources, and the one layer scratch.
    void build_w4a4() {
        namespace i4 = strix::moe_core::grouped_iu4_g64;
        namespace r4 = strix::moe_core::grouped_iu4a4_csr;
        w4a4_layers.assign(c.layers, std::nullopt);
        const auto started = std::chrono::steady_clock::now();
        const auto policy = STRIX_A4_POLICY(strix::model_data::hy4_flash::moe);
        const auto recipe = i4::recipe(policy, false, i4::Activation::rot, i4::Arm::p1);
        if (!recipe.ok || recipe.activation != i4::Activation::rot || recipe.smooth_gate_up || recipe.smooth_down) {
            std::fprintf(stderr, "hy4 W4A4 prefill experts: the model's a4_policy is outside the rot class (rotation, group, "
                                 "weight rule or a calibrated smoothing fold); incumbent kernels\n");
            return;
        }
        const auto rule = r4::weight_rule(recipe.weight);
        const unsigned L = c.latent, I = c.expert_ff, E = c.experts;
        if (!r4::supported(L, I) || !i4::rot_shape(L, I)) {
            std::fprintf(stderr, "hy4 W4A4 prefill experts: geometry %u x %u outside the rot class; incumbent kernels\n", L, I);
            return;
        }
        std::size_t scratch_bytes = 0, step_bytes = 0;
        std::uint32_t full_layers = 0, gate_up_layers = 0;
        for (std::uint32_t l = first; l < last; ++l) {
            if (c.dense[l]) continue;
            const auto mode = i4::layer_mode(policy, l, i4::Arm::p1);
            if (mode == i4::LayerMode::none) continue;
            const bool full = mode == i4::LayerMode::full;
            const Tensor* m[3] = {&t(blk(l, "ffn_gate_exps.weight")), &t(blk(l, "ffn_up_exps.weight")), &t(blk(l, "ffn_down_exps.weight"))};
            const auto shaped = [&](const Tensor& x, std::uint64_t k, std::uint64_t n) {
                return x.p && x.dims.size() == 3U && x.dims[0] == k && x.dims[1] == n && x.dims[2] == E &&
                       strix::ggml_dequant::supported(x.type) && x.bytes == std::uint64_t{E} * n * strix::ggml_dequant::row_bytes(x.type, k);
            };
            if (!shaped(*m[0], L, I) || !shaped(*m[1], L, I) || m[0]->type != m[1]->type || !r4::gguf_streamable(m[0]->type) ||
                (full && (!shaped(*m[2], I, L) || !r4::gguf_streamable(m[2]->type)))) {
                std::fprintf(stderr, "hy4 W4A4 prefill experts: layer %u keeps the incumbent kernels (stored types / shapes)\n", l);
                continue;
            }
            const std::size_t gu_row = strix::ggml_dequant::row_bytes(m[0]->type, L);
            const std::size_t dn_row = full ? strix::ggml_dequant::row_bytes(m[2]->type, I) : 0U;
            const std::size_t expert_bytes[3] = {std::size_t{I} * gu_row, std::size_t{I} * gu_row, std::size_t{L} * dn_row};
            const auto steps = r4::step_table_from_gguf(
                [&](unsigned mat, unsigned e, std::span<std::byte> dst) {
                    check(hipMemcpy(dst.data(), m[mat]->p + std::size_t{e} * expert_bytes[mat], dst.size(), hipMemcpyDeviceToHost),
                          "W4A4 expert bank read");
                },
                m[0]->type, m[2]->type, E, L, I, full, rule);
            auto* device = alloc<float>(steps.size());
            check(hipMemcpy(device, steps.data(), steps.size() * 4U, hipMemcpyHostToDevice), "W4A4 step table upload");
            i4::LayerImage im{};
            im.experts = E;
            im.hidden = L;
            im.intermediate = I;
            im.activation = i4::Activation::rot;
            im.down_a4 = full;
            im.steps[0] = device;
            im.steps[1] = full ? device + std::size_t{E} * i4::rot_step_count(L, 2U * I) : nullptr;
            im.stream.gate = m[0]->p;
            im.stream.up = m[1]->p;
            im.stream.down = full ? m[2]->p : nullptr;
            im.stream.gate_up_row_bytes = gu_row;
            im.stream.gate_up_expert_bytes = expert_bytes[0];
            im.stream.down_row_bytes = dn_row;
            im.stream.down_expert_bytes = expert_bytes[2];
            im.stream.gate_up_type = m[0]->type;
            im.stream.down_type = m[2]->type;
            w4a4_layers[l] = im;
            scratch_bytes = std::max(scratch_bytes, r4::stream_layout(E, L, I, full).bytes);
            step_bytes += steps.size() * 4U;
            ++(full ? full_layers : gate_up_layers);
        }
        if (full_layers + gate_up_layers == 0U) return;
        auto* scratch = alloc<std::uint8_t>(scratch_bytes);  // hipMalloc: 256-byte aligned
        for (auto& im : w4a4_layers)
            if (im) im->stream.scratch = scratch;
        strix::moe_q4k_a8::known_rows::reserve_prefill_w4a4(rmax, L, I, E, c.top_k);
        std::fprintf(stderr, "hy4 W4A4 prefill experts: %u layers full + %u gate/up only (a4_policy %s), image stream "
                             "(step tables %.1f MiB, one layer scratch %.1f MiB), built in %.1f s\n",
                     full_layers, gate_up_layers, std::string(i4::identity(recipe.activation, recipe.weight)).c_str(),
                     static_cast<double>(step_bytes) / 1048576.0, static_cast<double>(scratch_bytes) / 1048576.0,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    }

    [[nodiscard]] bool w4a4_int4_decode_active(std::uint32_t l) const noexcept {
        return w4a4_int4_replaced && l < w4a4_int4_layers.size() && w4a4_int4_layers[l].has_value();
    }

    // Single-row (R=1) W4A8 routed expert decode directly from resident W4A4ExpertBank (0 B extra UMA).
    // Works for single-node (nk = top_k) and TP2 (nk = top_k / 2), eager and HIP-graph-captured.
    void experts_decode_w4a4_row(std::uint32_t l, const float* z_r, const std::uint32_t* ids_r, float* raw_r,
                                 std::uint32_t nk) {
        std::uint32_t* const ps = dstatus_all + 8U * std::size_t{l};
        std::uint32_t* const ds = ps + 4;
        w4_int4::DecodeRowArgs args{};
        args.bank = &*w4a4_int4_layers[l];
        args.input = z_r;
        args.routes = ids_r;
        args.top_k = nk;
        args.swiglu_limit = c.swiglu_limit;
        args.tok_a8 = {pcodes, pdeltas, reinterpret_cast<std::int32_t*>(psums)};
        args.pout = pout;
        args.inner_a8 = {dcodes, ddeltas, reinterpret_cast<std::int32_t*>(dsums)};
        args.rawdots = raw_r;
        args.gate_status = ps;
        args.down_status = ds;
        check(w4_int4::enqueue_decode_w4a8_row(args, s), "w4a4 int4 decode row");
    }

    // Native int4_g128 -> fwht128 iu4 (W4A4) MoE prefill weight banks (moe_core/hip_moe_int4_g128_w4a4.hpp).
    // Converts on GPU using STRIX_HY4_PF_W4A4_RULE (amax|mse_clip|mse_s16, default amax). Keeps native int4_g128 intact
    // when UMA headroom suffices for dual residency; otherwise replaces native int4_g128 banks matrix-by-matrix (+612 MiB
    // peak, 0 B steady-state UMA overhead) and decodes/verifies directly from W4A4ExpertBank via enqueue_decode_w4a8_*.
    void build_w4a4_int4() {
        w4a4_int4_layers.assign(c.layers, std::nullopt);
        w4a4_int4_replaced = false;
        if (!pf_w4a4_int4 || rmax == 0U || int4_g128_fp32_ref) return;
        w4a4_int4_rule = parse_w4a4_int4_rule();
        w4a4_int4_phase_blocks = w4_int4::prefill_phase_blocks_switch();
        w4a4_int4_nt_weights = w4_int4::prefill_nontemporal_weights_switch();
        const unsigned L = c.latent, I = c.expert_ff, E = c.experts, K = c.top_k;
        const unsigned max_assignments = rmax * K;
        const unsigned max_batches = std::min(max_assignments, E + (max_assignments + w4_int4::kBatchCap - 1U) / w4_int4::kBatchCap);
        if (!w4_int4::supported_shape(L, I) || E == 0U || E > W4A4CsrPolicy::kExperts ||
            K == 0U || K > W4A4CsrPolicy::kTopK || max_batches == 0U || max_batches > 65535U) {
            std::fprintf(stderr, "hy4 W4A4 int4_g128 prefill: geometry (L=%u I=%u E=%u K=%u rmax=%u) unsupported; keeping incumbent\n",
                         L, I, E, K, rmax);
            return;
        }
        const std::size_t gu_src_bytes = std::size_t{E} * I * strix::weight::int4_g128::row_block_bytes(L);
        const std::size_t dn_src_bytes = std::size_t{E} * L * strix::weight::int4_g128::row_block_bytes(I);
        std::vector<std::uint32_t> eligible;
        for (std::uint32_t l = first; l < last; ++l) {
            if (c.dense[l] || rot_moe_active(l)) continue;
            const auto itg = w.find(blk(l, "ffn_gate_exps.weight"));
            const auto itu = w.find(blk(l, "ffn_up_exps.weight"));
            const auto itd = w.find(blk(l, "ffn_down_exps.weight"));
            if (itg == w.end() || itu == w.end() || itd == w.end()) continue;
            if (!itg->second.p || !itu->second.p || !itd->second.p) continue;
            if (itg->second.type != strix::hy4::kTensorTypeInt4G128 ||
                itu->second.type != strix::hy4::kTensorTypeInt4G128 ||
                itd->second.type != strix::hy4::kTensorTypeInt4G128)
                continue;
            if (itg->second.bytes != gu_src_bytes || itu->second.bytes != gu_src_bytes || itd->second.bytes != dn_src_bytes) continue;
            eligible.push_back(l);
        }
        if (eligible.empty()) return;

        const std::size_t gu_code_bytes = std::size_t{E} * w4_int4::matrix_code_bytes(I, L);
        const std::size_t gu_step_cnt = std::size_t{E} * w4_int4::matrix_step_count(I, L);
        const std::size_t dn_code_bytes = std::size_t{E} * w4_int4::matrix_code_bytes(L, I);
        const std::size_t dn_step_cnt = std::size_t{E} * w4_int4::matrix_step_count(L, I);
        const std::uint64_t layer_bytes =
            2ULL * (gu_code_bytes + gu_step_cnt * sizeof(float)) + (dn_code_bytes + dn_step_cnt * sizeof(float));
        const std::uint64_t total_bytes = layer_bytes * static_cast<std::uint64_t>(eligible.size());

        const auto ws_lay = w4_int4::compute_workspace_layout(rmax, max_assignments, L, I);
        const std::size_t csr_scratch_bytes = W4A4CsrPlan::scratch_bytes(rmax);

        std::size_t dev_free = 0U, dev_total = 0U;
        const bool dev_ok = (hipMemGetInfo(&dev_free, &dev_total) == hipSuccess);
        if (!dev_ok) (void)hipGetLastError();
        const auto host_mem = strix::host_memory::read_meminfo();
        const std::uint64_t host_usable = host_mem.ok ? strix::host_memory::usable_above_floor(host_mem) : 0ULL;
        const std::uint64_t avail = (dev_ok && host_mem.ok)
            ? std::min<std::uint64_t>(dev_free, host_usable)
            : (host_mem.ok ? host_usable : (dev_ok ? static_cast<std::uint64_t>(dev_free) : 0ULL));
        const std::uint64_t reserve = ws_lay.total_bytes + csr_scratch_bytes + 4ULL * strix::host_memory::kGiB;
        const bool keep_source = (avail >= total_bytes + reserve);

        const auto started = std::chrono::steady_clock::now();
        const auto convert_matrix = [&](const std::string& name, unsigned n, unsigned k,
                                        std::size_t code_bytes, std::size_t step_cnt) -> w4_int4::W4A4Matrix {
            auto& tw = w.at(name);
            const std::uint8_t* src_p = tw.p;
            auto* dst_codes = alloc<std::uint8_t>(code_bytes);
            auto* dst_steps = alloc<float>(step_cnt);
            check(w4_int4::enqueue_convert_int4_g128_to_w4a4(
                      src_p, E, n, k, w4a4_int4_rule, dst_codes, dst_steps, s),
                  "w4a4 int4 weight convert");
            if (!keep_source) {
                check(hipStreamSynchronize(s), "w4a4 int4 weight convert sync");
                tw.p = nullptr;
                (void)free_device(src_p);
            }
            return w4_int4::W4A4Matrix{dst_codes, dst_steps};
        };

        for (const std::uint32_t l : eligible) {
            w4_int4::W4A4ExpertBank bank{};
            bank.gate = convert_matrix(blk(l, "ffn_gate_exps.weight"), I, L, gu_code_bytes, gu_step_cnt);
            bank.up = convert_matrix(blk(l, "ffn_up_exps.weight"), I, L, gu_code_bytes, gu_step_cnt);
            bank.down = convert_matrix(blk(l, "ffn_down_exps.weight"), L, I, dn_code_bytes, dn_step_cnt);
            bank.experts = E;
            bank.hidden = L;
            bank.inter = I;
            w4a4_int4_layers[l] = bank;
        }
        if (keep_source) check(hipStreamSynchronize(s), "w4a4 int4 weight convert sync");
        w4a4_int4_replaced = !keep_source;

        pr.w4a4_int4_ws = alloc<std::uint8_t>(ws_lay.total_bytes);
        pr.w4a4_int4_ws_bytes = ws_lay.total_bytes;
        pr.w4a4_csr_scratch = alloc<unsigned>((csr_scratch_bytes + sizeof(unsigned) - 1U) / sizeof(unsigned));

        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        const double gib = static_cast<double>(total_bytes) / 1073741824.0;
        const double ws_mib = static_cast<double>(ws_lay.total_bytes + csr_scratch_bytes) / 1048576.0;
        report.queue_line += "prefill w4a4_int4 contract=" + std::string(w4_int4::kContractIdentity) +
                             " rule=" + w4a4_int4_rule_name(w4a4_int4_rule) +
                             " phase_blocks=" + std::to_string(w4a4_int4_phase_blocks) +
                             " nt_weights=" + (w4a4_int4_nt_weights ? "1" : "0") +
                             " layers=" + std::to_string(eligible.size()) +
                             " GiB=" + std::to_string(gib) +
                             " ws_MiB=" + std::to_string(ws_mib) +
                             " freed_source=" + (keep_source ? "0" : "1") +
                             " s=" + std::to_string(sec) + "\n";
        std::fprintf(stderr,
                     "hy4 W4A4 int4_g128 prefill experts: %zu layers (rule=%s, phase_blocks=%u, nt_weights=%d, %.2f GiB, ws %.2f MiB, freed_source=%d), built in %.2f s\n",
                     eligible.size(), w4a4_int4_rule_name(w4a4_int4_rule), w4a4_int4_phase_blocks,
                     w4a4_int4_nt_weights ? 1 : 0, gib, ws_mib, keep_source ? 0 : 1, sec);
    }

    void build_q6() {
        namespace hp = strix::hy4::profile;
        if (q6_set.empty()) return;
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::uint8_t> source, copy;
        std::uint64_t copy_bytes = 0, source_bytes = 0, other = 0, blocks = 0, exact = 0, calibrated = 0;
        double error = 0.0, energy = 0.0;
        const auto qs = hp::decode_q6_set(q6_set);
        // ":gptq": one layer's moments at a time (w is name-ordered, so a layer's tensors are contiguous); one inverse
        // factor per input, shared by the classes that read it, computed only on a cache miss. Cache: the coder is
        // deterministic, so a copy is stored content-addressed (FNV-1a 64 of the coder tag, the moments file bytes and
        // the damping and the source Q8_0 bytes) in <calib dir>/q6p32/ and reused by later loads of the same inputs.
        namespace calib = strix::weight::calib;
        namespace gq = strix::weight::lowbit::gptq;
        struct Calib {
            const calib::InputMoments* in = nullptr;
            std::vector<float> factor, importance;
            std::vector<std::uint8_t> dead;
        };
        const auto fnv = [](std::uint64_t h, const void* p, std::size_t n) {
            const auto* b = static_cast<const unsigned char*>(p);
            for (std::size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ULL;
            return h;
        };
        const std::string base_part(hp::sidecar_base_path(part_paths.at(0).string()));
        const std::string calib_dir = base_part + std::string(hp::decode_q6_calib_suffix);
        // stats of a calibrated copy over the source values (same sums as the requantizer's, from the stored bytes)
        const auto q6_stats = [](const std::vector<std::uint8_t>& src, const std::vector<std::uint8_t>& coded, std::uint32_t N,
                                 std::uint32_t K) {
            namespace fb = strix::numeric::f16_bits;
            std::vector<std::uint8_t> back(src.size());
            strix::q6p::to_q8_0(coded.data(), N, K, back.data());
            strix::q6p::RequantStats st;
            st.blocks = std::uint64_t{N} * (K / 32U);
            const auto half = [](const std::uint8_t* p) {
                return static_cast<double>(fb::f16_bits_to_f32(static_cast<std::uint16_t>(p[0] | p[1] << 8)));
            };
            for (std::uint64_t b = 0; b < st.blocks; ++b) {
                const double d8 = half(src.data() + b * 34U), d6 = half(back.data() + b * 34U);
                for (unsigned i = 0; i < 32U; ++i) {
                    const double v = static_cast<double>(static_cast<float>(d8) *
                                                         static_cast<float>(static_cast<signed char>(src[b * 34U + 2U + i])));
                    const double diff = v - d6 * static_cast<double>(static_cast<signed char>(back[b * 34U + 2U + i]));
                    st.error += diff * diff;
                    st.energy += v * v;
                }
            }
            return st;
        };
        std::optional<calib::MomentSet> moments;
        std::map<std::string, Calib> factors;
        std::string moments_layer;
        std::uint64_t moments_digest = 0, cache_hits = 0;
        const auto calibration = [&](const std::string& name, std::uint32_t K) -> Calib* {
            const auto cls = hp::decode_iu4_class(name);
            const auto layer = name.substr(4U, name.find('.', 4U) - 4U);
            if (layer != moments_layer) {
                moments_layer = layer;
                moments.reset();
                factors.clear();
                const auto path = hp::decode_q6_moments(base_part, static_cast<unsigned>(std::stoul(layer)));
                if (std::filesystem::exists(path)) {
                    moments.emplace(calib::MomentSet::read(path));
                    std::ifstream fin(path, std::ios::binary);
                    std::vector<char> chunk(1U << 20);
                    moments_digest = fnv(0xcbf29ce484222325ULL, "q6p32-gptq-v2", 13U);
                    while (fin.read(chunk.data(), static_cast<std::streamsize>(chunk.size())) || fin.gcount() > 0)
                        moments_digest = fnv(moments_digest, chunk.data(), static_cast<std::size_t>(fin.gcount()));
                }
            }
            if (!moments) return nullptr;
            const bool sibling = std::ranges::find(hp::decode_q6_shared_input, cls) != std::end(hp::decode_q6_shared_input);
            for (const auto& in : moments->inputs()) {
                const bool feeds = std::ranges::any_of(in.consumers, [&](const std::string& consumer) {
                    if (consumer == name) return true;
                    return sibling && std::ranges::any_of(hp::decode_q6_shared_input, [&](std::string_view s) {
                               return consumer == "blk." + layer + "." + std::string(s) + ".weight";
                           });
                });
                if (!feeds) continue;
                if (in.layout != calib::MomentLayout::full || in.width != K)
                    throw std::invalid_argument("hy4 decode_q6 gptq: moments of " + in.name + " do not fit " + name);
                auto& entry = factors[in.name];
                entry.in = &in;
                return &entry;
            }
            return nullptr;
        };
        for (const auto& [name, tw] : w) {
            if (!hp::set_admits(qs.classes, hp::decode_iu4_class(name)) || iu4.sources.count(tw.p) != 0U) continue;
            if (tw.type != 8U) {  // another format: not a Q8_0 q8_rows site, keeps its own path
                ++other;
                continue;
            }
            if (tw.dims.size() != 2U || tw.dims[0] % 32U != 0U || tw.bytes != row_bytes(8U, static_cast<std::uint32_t>(tw.dims[0])) * tw.dims[1])
                throw std::invalid_argument("hy4 decode_q6: " + name + " is not a Q8_0 matrix of 32-wide blocks");
            const auto K = static_cast<std::uint32_t>(tw.dims[0]), N = static_cast<std::uint32_t>(tw.dims[1]);
            source.resize(tw.bytes);
            check(hipMemcpy(source.data(), tw.p, tw.bytes, hipMemcpyDeviceToHost), "q6 source read");
            copy.resize(strix::q6p::q6p32_bytes(N, K));
            Calib* cal = qs.gptq ? calibration(name, K) : nullptr;
            strix::q6p::RequantStats stats;
            if (cal) {
                const double damp = strix::q6p::calibrated_damp(cal->in->rows, K);
                char hex[17];
                std::snprintf(hex, sizeof hex, "%016llx",
                              static_cast<unsigned long long>(fnv(fnv(moments_digest, &damp, sizeof damp), source.data(), source.size())));
                const auto cached = std::filesystem::path(calib_dir) / "q6p32" / (name + "." + hex + ".bin");
                std::error_code ec;
                const auto size = std::filesystem::file_size(cached, ec);
                if (!ec && size == copy.size()) {
                    std::ifstream fin(cached, std::ios::binary);
                    fin.read(reinterpret_cast<char*>(copy.data()), static_cast<std::streamsize>(copy.size()));
                    if (!fin) throw std::runtime_error("hy4 decode_q6 gptq: cannot read " + cached.string());
                    ++cache_hits;
                } else {
                    if (cal->factor.empty()) {
                        cal->factor = gq::inverse_factor(cal->in->h, K, damp, cal->dead, 16U);
                        cal->importance.resize(K);
                        for (std::uint32_t j = 0; j < K; ++j) cal->importance[j] = static_cast<float>(cal->in->diagonal(j));
                    }
                    static_cast<void>(strix::q6p::requantize_q8_0_q6p32(source.data(), N, K, copy.data(),
                                                                        {cal->factor.data(), cal->dead.data(), cal->importance.data()}));
                    std::filesystem::create_directories(cached.parent_path(), ec);
                    const auto tmp = cached.string() + ".tmp";
                    std::ofstream fout(tmp, std::ios::binary);
                    fout.write(reinterpret_cast<const char*>(copy.data()), static_cast<std::streamsize>(copy.size()));
                    fout.close();
                    if (fout) std::filesystem::rename(tmp, cached, ec);  // a failed write leaves no cache entry
                }
                stats = q6_stats(source, copy, N, K);
                ++calibrated;
            } else {
                stats = strix::q6p::requantize_q8_0_q6p32(source.data(), N, K, copy.data());
            }
            void* d = nullptr;
            check(hipMalloc(&d, copy.size()), "q6 copy allocation");
            q6.copies.emplace_back(tw.p, d);  // owned before the upload can throw
            check(hipMemcpy(d, copy.data(), copy.size(), hipMemcpyHostToDevice), "q6 copy upload");
            // lossy: the copy replaces the Q8_0 tensor in every <= 8-row window (step, drafter and verify rows read it)
            strix::q6p::register_tensor(tw.p, {static_cast<const unsigned char*>(d), N, K, strix::q6p::Kind::q6p32, true, true});
            q6.sources.insert(tw.p);
            copy_bytes += copy.size();
            source_bytes += tw.bytes;
            blocks += stats.blocks;
            exact += stats.exact_blocks;
            error += stats.error;
            energy += stats.energy;
        }
        if (q6.copies.empty()) throw std::invalid_argument("hy4 decode_q6: no Q8_0 matrix of the classes " + q6_set);
        if (qs.gptq && calibrated == 0U) {
            std::fprintf(stderr, "hy4 decode_q6: :gptq requested but no calibration moments found in %s; falling back to RTN Q6P32\n",
                         calib_dir.c_str());
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        report.queue_line += "decode q6 set=" + q6_set + " tensors=" + std::to_string(q6.copies.size()) + " other_format=" +
                             std::to_string(other) + " source_GiB=" + std::to_string(static_cast<double>(source_bytes) / 1073741824.0) +
                             " copy_GiB=" + std::to_string(static_cast<double>(copy_bytes) / 1073741824.0) + " exact_blocks=" +
                             std::to_string(exact) + "/" + std::to_string(blocks) + " rel_sq_error=" +
                             std::to_string(energy > 0.0 ? error / energy : 0.0) +
                             (qs.gptq ? " coder=gptq calibrated=" + std::to_string(calibrated) + " cache_hits=" +
                                            std::to_string(cache_hits)
                                      : std::string(" coder=rtn")) +
                             " s=" + std::to_string(sec) + "\n";
    }
    // One grouped q8_rows launch reads one copy kind for all its parts (q8_rows q6_site: every segment or none; an IU4
    // copy runs alone): group only when no part has an IU4 copy and either all or none have a Q6 copy.
    [[nodiscard]] bool groupable(std::initializer_list<std::string> names) const {
        std::size_t with_q6 = 0;
        for (const auto& name : names) {
            const auto it = w.find(name);
            if (it == w.end() || iu4.sources.count(it->second.p) != 0U) return false;
            with_q6 += q6.sources.count(it->second.p);
        }
        return with_q6 == 0U || with_q6 == names.size();
    }
    void linear(const std::string& name, const float* x, std::uint32_t width, std::uint32_t outputs, float* y, bool round = true,
                const float* bias = nullptr) {
        if (rot_linear_rows(name, x, width, outputs, 1U, y, round, bias)) return;
        const auto& tw = t(name);
        if (head_q8 != nullptr && name == "output.weight") {
            if (tw.dims.at(0) != width) throw std::runtime_error("hy4 hip forward: shape of " + name);
            return linear(head_q8, 8U, x, width, outputs, y, round, bias);
        }
        if (tw.dims.at(0) != width || tw.bytes != row_bytes(tw.type, width) * outputs)
            throw std::runtime_error("hy4 hip forward: shape of " + name);
        linear(tw.p, tw.type, x, width, outputs, y, round, bias);
    }

    // linear() (no rounding) over `groups` weight slices of [outputs][width] in ONE launch of the shared grouped dense rows:
    // group g = slice gids[g] (device ids, no host read) or g, input x + g * x_stride, output y + g * y_stride; every output
    // bitwise equal to its own linear() call (tests/hip_dense_rows_tile_tests.hip).
    void linear_groups(const std::uint8_t* weights, std::uint32_t type, std::uint64_t slice_bytes, std::uint32_t slices,
                       const std::uint32_t* gids, std::uint32_t groups, const float* x, std::uint32_t x_stride, std::uint32_t width,
                       std::uint32_t outputs, float* y, std::uint32_t y_stride) {
        HipDenseRowsView v;
        v.x = x;
        v.input = HipActivationStorage::fp32;
        v.weights = weights;
        v.ggml_type = type;
        v.width = width;
        v.outputs = outputs;
        v.out = y;
        v.groups = groups;
        v.group_ids = gids;
        v.group_slices = slices;
        v.group_weight_bytes = slice_bytes;
        v.group_x_stride = x_stride;
        v.group_out_stride = y_stride;
        launch_hip_dense_rows(v, s);
        check(hipGetLastError(), "grouped linear launch");
    }

    // ---- exact tensor parallelism (Forward::enable_tp; strix/hy4/tp_layout.hpp) ----
    // Rows [r.first, r.first + r.count) of the Linear `name` (outputs rows) into y + r.first: the same launch as linear()
    // over fewer rows. Every output row is its own dot product, so the rows a rank computes carry the one-node bits; the
    // whole range is the one-node call itself.
    void linear_rows(const std::string& name, const float* x, std::uint32_t width, std::uint32_t outputs, htp::Range r, float* y,
                     bool round = true) {
        const auto& tw = t(name);
        if (tw.dims.at(0) != width || tw.bytes != row_bytes(tw.type, width) * outputs || r.first + r.count > outputs)
            throw std::runtime_error("hy4 hip forward: shape of " + name);
        if (r.first == 0U && r.count == outputs && rot_linear_rows(name, x, width, outputs, 1U, y, round, nullptr))
            return;
        if (rot_head.rows != 0U && name == "output.weight")
            throw std::logic_error("hy4 hip forward: rot-lut head under a row share");
        // The step() decode head reads its vocabulary rows here (whole range on one node, a half under TP): the FAST head copy
        // applies to it exactly as to linear("output.weight").
        const bool q8_head = head_q8 != nullptr && name == "output.weight";
        const std::uint8_t* base = q8_head ? head_q8 : tw.p;
        const std::uint32_t type = q8_head ? 8U : tw.type;
        linear(base + row_bytes(type, width) * r.first, type, x, width, static_cast<std::uint32_t>(r.count), y + r.first, round);
    }
    // Same-input Q8_0 projections (each a rounded linear_rows() call) as ONE launch of the shared q8_rows::LinearGroupF32:
    // Each part writes rows [r.first, r.first + r.count) into y + r.first. Use the incumbent separate calls if the
    // shared grouped launch cannot represent every part.
    struct GroupPart {
        std::string name;
        std::uint32_t outputs;
        htp::Range r;
        float* y;
    };
    bool try_linear_group(const float* x, std::uint32_t width, std::initializer_list<GroupPart> parts) {
        if (!decode_fuse || !store_epilogue || width % 32U != 0U || parts.size() > strix::q8_rows::kMaxSegments)
            return false;
        strix::q8_rows::LinearGroupF32 site{};
        site.input[0] = x;
        site.width = width;
        site.outputs = 0U;
        for (const auto& p : parts) {
            const auto& weight = t(p.name);
            if (weight.type != 8U || weight.dims.at(0) != width || weight.bytes != row_bytes(8U, width) * p.outputs ||
                p.r.first > p.outputs || p.r.count == 0U || p.r.count > p.outputs - p.r.first || p.r.count % 4U != 0U)
                return false;
            const auto m = site.segments.count++;
            const auto rows = static_cast<std::uint32_t>(p.r.count);
            site.segments.weights[m] = weight.p + row_bytes(8U, width) * p.r.first;
            site.segments.first[m + 1U] = site.segments.first[m] + rows;
            site.out[m] = p.y + p.r.first;
            site.bias[m] = nullptr;
            site.round[m] = true;
            site.outputs += rows;
        }
        strix::q8_rows::launch(site, false, s);
        check(hipGetLastError(), "q8 rows group launch");
        return true;
    }
    [[nodiscard]] htp::Range share(std::size_t n) const { return tp.world == 1U ? htp::Range{0U, n} : htp::half(n, tp.rank); }
    // The symmetric swap of the two halves of `buffer` (slot = one half), stream-ordered after its producers.
    void tp_gather(void* buffer, std::size_t slot_bytes) {
        strix::xport::tp_join_exec::swap(tp.gather, s, buffer, slot_bytes, slot_bytes, tp.calls);
    }
    // The next of the two wire buffers, for a join of `slot` values per rank.
    std::uint16_t* tp_wire(std::size_t per_rank) {
        return tp.wire.next(per_rank);
    }
    std::uint32_t* tp_wire_i8(std::size_t per_rank) {
        return tp.wire_i8.next(strix::pair::int8_g256_wire::wire_words(per_rank));
    }
    [[nodiscard]] std::size_t tp_join_bytes(std::size_t per_rank) const noexcept {
        if (tp.int8_wire) return strix::pair::int8_g256_wire::wire_bytes(per_rank);
        if (tp.bf16) return strix::pair::bf16_wire::wire_bytes(per_rank);
        return per_rank * 4U;
    }
    [[nodiscard]] std::size_t tp_ar85_bytes(std::uint32_t R) const noexcept {
        return tp_join_bytes(std::size_t{R} * c.hidden);
    }
    [[nodiscard]] std::size_t tp_ar85_layer_bytes(std::uint32_t R, std::uint32_t layer) const noexcept {
        const std::size_t base = tp_ar85_bytes(R);
        if (tp_engram_ex.active && htp::engram_exchange_pair_at_layer(tp_engram_ex.plan, layer) >= 0) {
            return htp::make_piggyback_layout(base, tp_engram_ex.ord_bytes).slot_bytes;
        }
        return base;
    }
    void linear_col_split(const Tp::ColSplitWeight& cw, const float* x, std::uint32_t R, float* y, bool round = true) {
        if (R == 1U) linear(cw.p, 8U, x, cw.in_cols, cw.out_rows, y, round);
        else linear_vrows_w(cw.p, 8U, x, cw.in_cols, cw.out_rows, R, y, round, nullptr);
    }
    // TP2 Push-2 [R, hidden] AllReduce (rank0 + rank1 -> BF16-rounded dst) with optional L0/L10 Engram piggyback.
    void tp_allreduce_hidden(const float* local_partial, float* dst, std::uint32_t R, int engram_layer = -1,
                             std::size_t next_bytes = 0U) {
        const std::size_t elems = std::size_t{R} * c.hidden;
        const int pair = (engram_layer >= 0 && tp_engram_ex.active)
                             ? htp::engram_exchange_pair_at_layer(tp_engram_ex.plan, static_cast<std::uint32_t>(engram_layer))
                             : -1;
        if (pair >= 0) {
            const std::uint32_t local_ord = htp::engram_local_ordinal_for_pair(static_cast<std::uint32_t>(pair), tp.rank);
            const std::uint32_t peer_ord = htp::engram_peer_ordinal_for_pair(static_cast<std::uint32_t>(pair), tp.rank);
            if (tp_engram_ex.job != nullptr) {
                if (const auto wseq = tp_engram_ex.job->wait_seq(local_ord); wseq != 0U) {
                    engram_ready->wait_on_stream(s, wseq);
                    tp_engram_ex.waited_mask |= (1U << local_ord);
                }
            }
            const auto layout = htp::make_piggyback_layout(tp_ar85_bytes(R), tp_engram_ex.ord_bytes);
            std::uint8_t* const pbuf = tp_engram_wire_next(layout.slot_bytes);
            std::uint8_t* const slot_mine = pbuf + std::size_t{tp.rank} * layout.slot_bytes;
            std::uint8_t* const slot_peer = pbuf + std::size_t{1U - tp.rank} * layout.slot_bytes;
            if (tp.int8_wire) {
                namespace xiw = strix::xport::int8_g256_wire;
                check(xiw::enqueue_pack_rows(local_partial, reinterpret_cast<std::uint32_t*>(slot_mine), R, c.hidden, s),
                      "tp ar85 engram piggyback int8 pack");
            } else if (tp.bf16) {
                check(xbw::enqueue_pack(local_partial, reinterpret_cast<std::uint16_t*>(slot_mine), elems, flag, s),
                      "tp ar85 engram piggyback bf16 pack");
            } else {
                check(hipMemcpyAsync(slot_mine, local_partial, layout.payload_bytes, hipMemcpyDeviceToDevice, s),
                      "tp ar85 engram piggyback f32 pack");
            }
            check(hipMemcpyAsync(slot_mine + layout.engram_offset, tp_engram_ex.local_host[local_ord],
                                 layout.engram_bytes, hipMemcpyHostToDevice, s),
                  "tp ar85 engram piggyback upload");
            strix::xport::tp_join_exec::swap(tp.gather, s, pbuf, layout.slot_bytes, layout.slot_bytes, tp.calls, next_bytes);
            if (tp.int8_wire) {
                namespace xiw = strix::xport::int8_g256_wire;
                check(xiw::enqueue_sum_rows(reinterpret_cast<const std::uint32_t*>(pbuf),
                                            reinterpret_cast<const std::uint32_t*>(pbuf + layout.slot_bytes),
                                            dst, R, c.hidden, s),
                      "tp ar85 engram piggyback int8 sum");
            } else if (tp.bf16) {
                check(xbw::enqueue_place({reinterpret_cast<const std::uint16_t*>(pbuf), layout.slot_bytes / 2U, 0U,
                                          elems, elems, 1U, tp.ar85_f32, 2U * elems},
                                         s),
                      "tp ar85 engram piggyback bf16 widen");
                strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(
                    nullptr, tp.ar85_f32, tp.ar85_f32 + elems, dst, R, s);
            } else {
                strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(
                    nullptr, reinterpret_cast<const float*>(pbuf),
                    reinterpret_cast<const float*>(pbuf + layout.slot_bytes), dst, R, s);
            }
            check(hipMemcpyAsync(tp.engram_remote + std::size_t{peer_ord} * tp.engram_remote_stride,
                                 slot_peer + layout.engram_offset, layout.engram_bytes, hipMemcpyDeviceToDevice, s),
                  "tp ar85 engram piggyback store peer");
            tp_engram_ex.exchanged_mask |= (1U << peer_ord);
            return;
        }
        if (tp.int8_wire) {
            const std::size_t slot_words = strix::pair::int8_g256_wire::aligned_slot_words(elems);
            std::uint32_t* const wbuf = tp.ar85_i8.next(slot_words);
            strix::xport::tp_join_exec::allreduce_int8_g256_wire(
                tp.gather, s, local_partial, dst, wbuf, R, c.hidden, tp.rank, tp.calls,
                [](hipError_t e, const char* what) { check(e, what); }, next_bytes);
            return;
        }
        if (tp.bf16) {
            std::uint16_t* const wbuf = tp_wire(elems);
            check(xbw::enqueue_pack(local_partial, wbuf + std::size_t{tp.rank} * elems, elems, flag, s), "tp ar85 bf16 pack");
            const std::size_t bytes = bf16_wire::wire_bytes(elems);
            strix::xport::tp_join_exec::swap(tp.gather, s, wbuf, bytes, bytes, tp.calls, next_bytes);
            check(xbw::enqueue_place({wbuf, elems, 0U, elems, elems, 1U, tp.ar85_f32, 2U * elems}, s),
                  "tp ar85 bf16 widen");
            strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(
                nullptr, tp.ar85_f32, tp.ar85_f32 + elems, dst, R, s);
            return;
        }
        float* const tmp = tp.ar85_f32;
        check(hipMemcpyAsync(tmp + std::size_t{tp.rank} * elems, local_partial, elems * sizeof(float), hipMemcpyDeviceToDevice, s),
              "tp ar85 f32 copy");
        strix::xport::tp_join_exec::swap(tp.gather, s, tmp, elems * sizeof(float), elems * sizeof(float), tp.calls, next_bytes);
        strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(
            nullptr, tmp, tmp + elems, dst, R, s);
    }
    std::uint8_t* tp_engram_wire_next(std::size_t slot_bytes) {
        if (slot_bytes > tp.engram_wire_slot)
            throw std::logic_error("hy4 hip forward: tp engram piggyback larger than its slot");
        tp.engram_wire_flip ^= 1U;
        return tp.engram_wire + std::size_t{tp.engram_wire_flip} * 2U * tp.engram_wire_slot;
    }
    // The join of a step share: `base` = [2][per_rank] FP32 (slot q = rank q's share).
    // With STRIX_TP2_WIRE_INT8=1: lossy INT8_G256 wire. With tp.bf16 (default): exact BF16 wire. Otherwise FP32 gather.
    void tp_join(float* base, std::size_t per_rank, std::size_t next_per_rank = 0U, std::size_t next_bytes_override = 0U) {
        const std::size_t next_bytes = next_bytes_override != 0U ? next_bytes_override
                                     : next_per_rank             ? tp_join_bytes(next_per_rank)
                                                                 : 0U;
        if (tp.int8_wire) {
            std::uint32_t* const wbuf = tp_wire_i8(per_rank);
            strix::xport::tp_join_exec::join_int8_g256_wire(tp.gather, s, base, wbuf, per_rank, tp.rank, tp.calls,
                                                            [](hipError_t e, const char* what) { check(e, what); },
                                                            next_bytes);
            return;
        }
        if (!tp.bf16) {
            strix::xport::tp_join_exec::swap(tp.gather, s, base, per_rank * 4U, per_rank * 4U, tp.calls, next_bytes);
            return;
        }
        std::uint16_t* const wbuf = tp_wire(per_rank);
        strix::xport::tp_join_exec::join_bf16_wire(tp.gather, s, base, wbuf, per_rank, tp.rank, flag, tp.calls,
                                            [](hipError_t e, const char* what) { check(e, what); }, next_bytes);
    }
    // Same as tp_join, but when TP2 Engram ordinal sharding exchanges a pair on `layer` (L0 for {0,1}, L10 for {2,3}),
    // appends this rank's local ordinal raw bytes after the FFN wire payload in the SAME symmetric swap (0 extra RTTs).
    void tp_join_layer(float* base, std::size_t per_rank, std::uint32_t layer, std::size_t next_per_rank = 0U) {
        const int pair = tp_engram_ex.active ? htp::engram_exchange_pair_at_layer(tp_engram_ex.plan, layer) : -1;
        if (pair < 0) {
            tp_join(base, per_rank, next_per_rank);
            return;
        }
        const std::uint32_t local_ord = htp::engram_local_ordinal_for_pair(static_cast<std::uint32_t>(pair), tp.rank);
        const std::uint32_t peer_ord = htp::engram_peer_ordinal_for_pair(static_cast<std::uint32_t>(pair), tp.rank);
        if (tp_engram_ex.job != nullptr) {
            if (const auto wseq = tp_engram_ex.job->wait_seq(local_ord); wseq != 0U) {
                engram_ready->wait_on_stream(s, wseq);
                tp_engram_ex.waited_mask |= (1U << local_ord);
            }
        }
        const auto layout = htp::make_piggyback_layout(tp_join_bytes(per_rank), tp_engram_ex.ord_bytes);
        std::uint8_t* const pbuf = tp_engram_wire_next(layout.slot_bytes);
        std::uint8_t* const slot_mine = pbuf + std::size_t{tp.rank} * layout.slot_bytes;
        std::uint8_t* const slot_peer = pbuf + std::size_t{1U - tp.rank} * layout.slot_bytes;
        if (tp.int8_wire) {
            namespace xiw = strix::xport::int8_g256_wire;
            check(xiw::enqueue_pack(base + tp.rank * per_rank, reinterpret_cast<std::uint32_t*>(slot_mine), per_rank, s),
                  "tp engram piggyback int8 pack");
        } else if (tp.bf16) {
            check(xbw::enqueue_pack(base + tp.rank * per_rank, reinterpret_cast<std::uint16_t*>(slot_mine), per_rank, flag, s),
                  "tp engram piggyback bf16 pack");
        } else {
            check(hipMemcpyAsync(slot_mine, base + tp.rank * per_rank, layout.payload_bytes, hipMemcpyDeviceToDevice, s),
                  "tp engram piggyback f32 pack");
        }
        check(hipMemcpyAsync(slot_mine + layout.engram_offset, tp_engram_ex.local_host[local_ord], layout.engram_bytes,
                             hipMemcpyHostToDevice, s),
              "tp engram piggyback upload");
        const std::size_t next_bytes = next_per_rank ? tp_join_bytes(next_per_rank) : 0U;
        strix::xport::tp_join_exec::swap(tp.gather, s, pbuf, layout.slot_bytes, layout.slot_bytes, tp.calls, next_bytes);
        if (tp.int8_wire) {
            namespace xiw = strix::xport::int8_g256_wire;
            check(xiw::enqueue_place({reinterpret_cast<const std::uint32_t*>(pbuf), layout.slot_bytes / 4U,
                                      xiw::contract::groups(per_rank), 0U, per_rank, per_rank, 1U, base, 2U * per_rank},
                                     s),
                  "tp engram piggyback int8 widen");
        } else if (tp.bf16) {
            check(xbw::enqueue_place({reinterpret_cast<const std::uint16_t*>(pbuf), layout.slot_bytes / 2U, 0U, per_rank,
                                      per_rank, 1U, base, 2U * per_rank},
                                     s),
                  "tp engram piggyback bf16 widen");
        } else {
            check(hipMemcpyAsync(base + (1U - tp.rank) * per_rank, slot_peer, layout.payload_bytes, hipMemcpyDeviceToDevice, s),
                  "tp engram piggyback f32 place");
        }
        check(hipMemcpyAsync(tp.engram_remote + std::size_t{peer_ord} * tp.engram_remote_stride,
                             slot_peer + layout.engram_offset, layout.engram_bytes, hipMemcpyDeviceToDevice, s),
              "tp engram piggyback store peer");
        tp_engram_ex.exchanged_mask |= (1U << peer_ord);
    }
    void allocate_tp() {
        const std::size_t m = htp::moe(0U, c.top_k, c.latent, c.shared_ff).slot;
        const std::size_t max_rows = std::max<std::size_t>(1U, vr.max);
        const std::size_t ar_elems = max_rows * std::size_t{c.hidden};
        if (tp.moe == nullptr) tp.moe = alloc<float>(2U * m);
        if (tp.pick == nullptr) tp.pick = alloc<float>(4U * max_rows);
        if (vr.max != 0U && tp.rows == nullptr) {  // the largest join of a verify pass, per rank: o, f, dense act, MoE slot
            tp.rows_slot = std::size_t{vr.max} * std::max({std::size_t{32U} * c.v_head, std::size_t{c.hidden} / 2U,
                                                             std::size_t{c.dense_ff} / 2U, m});
            tp.rows = alloc<float>(4U * tp.rows_slot);
            tp.tids = alloc<std::uint32_t>(std::size_t{vr.max} * c.top_k);
        }
        if (vr.max != 0U && tp.trw == nullptr) {
            tp.trw = alloc<float>(std::size_t{vr.max} * (c.top_k / 2U));
        }
        const std::size_t wire_slot = std::max({tp.rows_slot, ar_elems, std::size_t{32U} * c.v_head,
                                                std::size_t{c.hidden} / 2U, std::size_t{c.dense_ff} / 2U, m});
        if (tp.wire.base() == nullptr) {  // the largest bf16 join: a verify pass's (rows_slot) or a step's (o, f, dense act, MoE)
            tp.wire.bind(alloc<std::uint16_t>(4U * wire_slot), wire_slot);
        }
        if (tp.int8_wire && tp.wire_i8.base() == nullptr) {
            const std::size_t i8_slot = strix::pair::int8_g256_wire::wire_words(wire_slot);
            tp.wire_i8.bind(alloc<std::uint32_t>(4U * i8_slot), i8_slot);
        }
        if (tp.ar85.active) {
            if (tp.ar85_f32 == nullptr) tp.ar85_f32 = alloc<float>(2U * ar_elems);
            if (tp.int8_wire && tp.ar85_i8.base() == nullptr) {
                const std::size_t ar_i8_slot = strix::pair::int8_g256_wire::aligned_slot_words(ar_elems);
                tp.ar85_i8.bind(alloc<std::uint32_t>(4U * ar_i8_slot), ar_i8_slot);
            }
        }
        if (tp.ep2.active && tp.ep2_plan == nullptr) {
            const std::uint64_t cb = a8::compact_union_plan_bytes(1U, c.top_k, tp.ep2.local_experts);
            tp.ep2_plan = alloc<std::uint8_t>(std::max<std::size_t>(cb, strix::moe::expert_union::plan_bytes));
        }
        if (tp.engram_shard && !c.engram_layers.empty()) {
            const std::size_t max_ord_bytes = max_rows * std::size_t{c.engram_heads()} * engram_raw_row_bytes();
            const std::size_t max_base_bytes = wire_slot * 4U;
            const auto layout = htp::make_piggyback_layout(max_base_bytes, max_ord_bytes);
            if (tp.engram_wire == nullptr) {
                tp.engram_wire_slot = layout.slot_bytes;
                tp.engram_wire = alloc<std::uint8_t>(4U * tp.engram_wire_slot);
            }
            if (tp.engram_remote == nullptr) {
                tp.engram_remote_stride = max_ord_bytes;
                tp.engram_remote = alloc<std::uint8_t>(c.engram_layers.size() * tp.engram_remote_stride);
            }
        }
    }
    bool ar85_weights_compatible() const {
        for (std::uint32_t l = 0; l < c.layers; ++l) {
            const std::string ao = blk(l, "attn_output.weight");
            const std::string fd = blk(l, c.dense[l] != 0U ? "ffn_down.weight" : "ffn_down_shexp.weight");
            if (rot_dense.count(ao) != 0U || rot_dense.count(fd) != 0U) return false;
            const auto ito = w.find(ao), itd = w.find(fd);
            if (ito == w.end() || itd == w.end()) return false;
            if (ito->second.type != 8U || itd->second.type != 8U) return false;
            const auto& lp = tp.ar85.layer_splits[l];
            if (ito->second.bytes != lp.attn_output.full_bytes() || itd->second.bytes != lp.ffn_down.full_bytes())
                return false;
        }
        return true;
    }
    void build_ar85_col_splits() {
        if (!tp.ar85.active || !tp.ar85_attn_out.empty()) return;
        tp.ar85_attn_out.resize(c.layers);
        tp.ar85_ffn_down.resize(c.layers);
        const auto slice_one = [&](const std::string& name, const htp::Q8_0ColSplit& sp) -> Tp::ColSplitWeight {
            const auto& tw = t(name);
            auto* dst = alloc<std::uint8_t>(static_cast<std::size_t>(sp.shard_bytes()));
            check(hipMemcpy2DAsync(dst, sp.row_bytes, tw.p + sp.row_byte_offset, sp.full_row_bytes, sp.row_bytes,
                                   sp.out_rows, hipMemcpyDeviceToDevice, s),
                  "ar85 q8 col split copy");
            if (const auto* orig_q6 = strix::q6p::find(tw.p);
                orig_q6 != nullptr && orig_q6->kind == strix::q6p::Kind::q6p32 &&
                orig_q6->rows == sp.out_rows && orig_q6->cols == sp.in_cols &&
                (sp.col_first % 256U) == 0U && (sp.col_count % 256U) == 0U) {
                const std::size_t q6_full_row = (sp.in_cols / 32U) * 26U;
                const std::size_t q6_slice_row = (sp.col_count / 32U) * 26U;
                const std::size_t q6_slice_off = (sp.col_first / 32U) * 26U;
                const std::size_t q6_bytes = sp.out_rows * q6_slice_row;
                void* d_q6 = nullptr;
                check(hipMalloc(&d_q6, q6_bytes), "ar85 q6 col split alloc");
                q6.copies.emplace_back(dst, d_q6);
                check(hipMemcpy2DAsync(d_q6, q6_slice_row, orig_q6->base + q6_slice_off, q6_full_row, q6_slice_row,
                                       sp.out_rows, hipMemcpyDeviceToDevice, s),
                      "ar85 q6 col split copy");
                strix::q6p::register_tensor(
                    dst, {static_cast<const unsigned char*>(d_q6), static_cast<std::uint32_t>(sp.out_rows),
                          static_cast<std::uint32_t>(sp.col_count), strix::q6p::Kind::q6p32, orig_q6->lossy,
                          orig_q6->replace_decode_windows});
                q6.sources.insert(dst);
            }
            return {dst, static_cast<std::uint32_t>(sp.col_count), static_cast<std::uint32_t>(sp.out_rows)};
        };
        for (std::uint32_t l = 0; l < c.layers; ++l) {
            const auto& lp = tp.ar85.layer_splits[l];
            tp.ar85_attn_out[l] = slice_one(blk(l, "attn_output.weight"), lp.attn_output);
            tp.ar85_ffn_down[l] = slice_one(blk(l, lp.dense ? "ffn_down.weight" : "ffn_down_shexp.weight"), lp.ffn_down);
        }
        check(hipStreamSynchronize(s), "ar85 col split sync");
    }
    bool ep2_weights_compatible(const htp::IdEp2Plan& plan) const {
        if (!plan.active || int4_g128_fp32_ref) return false;
        bool any_moe = false;
        for (std::uint32_t l = 0; l < c.layers; ++l) {
            if (c.dense[l] != 0U) continue;
            if (rot_moe_active(l)) return false;
            const auto itg = w.find(blk(l, "ffn_gate_exps.weight"));
            const auto itu = w.find(blk(l, "ffn_up_exps.weight"));
            const auto itd = w.find(blk(l, "ffn_down_exps.weight"));
            if (itg == w.end() || itu == w.end() || itd == w.end()) return false;
            if (!itg->second.p || !itu->second.p || !itd->second.p) return false;
            const a8::WeightOperand gate_op = weight_operand_of(itg->second.type);
            const a8::WeightOperand up_op = weight_operand_of(itu->second.type);
            const a8::WeightOperand down_op = weight_operand_of(itd->second.type);
            const bool gate_ok = (gate_op == a8::WeightOperand::q4_k || gate_op == a8::WeightOperand::int4_g128) &&
                                 up_op == gate_op;
            const bool down_ok = down_op == a8::WeightOperand::q4_k || down_op == a8::WeightOperand::q6_k ||
                                 down_op == a8::WeightOperand::int4_g128;
            if (!gate_ok || !down_ok) return false;
            const std::uint64_t g_exp = std::uint64_t{c.expert_ff} * a8::gate_row_bytes(gate_op, c.latent);
            const std::uint64_t d_exp = std::uint64_t{c.latent} * a8::down_row_bytes(down_op, c.expert_ff);
            const auto ok_size = [&](const Tensor& tw, std::uint64_t per_exp) {
                return tw.bytes == per_exp * c.experts || tw.bytes == per_exp * plan.local_experts;
            };
            if (!ok_size(itg->second, g_exp) || !ok_size(itu->second, g_exp) || !ok_size(itd->second, d_exp))
                return false;
            any_moe = true;
        }
        return any_moe;
    }
    // Slice trunk MoE expert banks [0, total_experts) -> [expert_first, expert_end) one tensor at a time,
    // freeing each full 512-expert buffer immediately so peak overhead is one tensor (~150 MiB) and
    // steady-state savings are -36.75 GiB/node on Hy4.1-INT4. No-op per tensor if already load-sharded.
    void shard_ep2_experts() {
        if (!tp.ep2.active) return;
        for (std::uint32_t l = 0; l < c.layers; ++l) {
            if (c.dense[l] != 0U) continue;
            for (const char* suffix : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
                const std::string name = blk(l, suffix);
                auto& tw = w.at(name);
                if (tw.dims.size() == 3U && tw.dims[2] == tp.ep2.local_experts) continue;  // already sharded at load
                const std::uint64_t per_expert = tw.bytes / c.experts;
                const std::uint64_t slice_off = std::uint64_t{tp.ep2.expert_first} * per_expert;
                const std::uint64_t slice_bytes = std::uint64_t{tp.ep2.local_experts} * per_expert;
                auto* dst = alloc<std::uint8_t>(static_cast<std::size_t>(slice_bytes));
                check(hipMemcpyAsync(dst, tw.p + slice_off, static_cast<std::size_t>(slice_bytes),
                                     hipMemcpyDeviceToDevice, s),
                      "ep2 expert shard copy");
                check(hipStreamSynchronize(s), "ep2 expert shard sync");
                const std::uint8_t* old_p = tw.p;
                const std::uint64_t old_bytes = tw.bytes;
                auto new_dims = tw.dims;
                if (new_dims.size() == 3U) new_dims[2] = tp.ep2.local_experts;
                tw = Tensor{dst, tw.type, std::move(new_dims), slice_bytes};
                (void)free_device(old_p);
                tp.ep2_saved_bytes += (old_bytes - slice_bytes);
            }
        }
        tp.ep2_sharded = true;
    }
    // Execute R rows of EP2-sharded trunk routed experts [tp.ep2.expert_first, tp.ep2.expert_end) using the
    // shared range-filtered union path. Supports R=1 (step/per-row) and R=2..8 (verify union) with identical bits.
    void expert_rows_ep2(std::uint32_t l, std::uint32_t R, const std::uint32_t* row_ids, float* raw_out,
                         const float* input, bool use_step_scratch) {
        const auto& wg = t(blk(l, "ffn_gate_exps.weight"));
        const auto& wu = t(blk(l, "ffn_up_exps.weight"));
        const auto& wd = t(blk(l, "ffn_down_exps.weight"));
        const a8::WeightOperand gate_op = weight_operand_of(wg.type);
        const a8::WeightOperand up_op = weight_operand_of(wu.type);
        const a8::WeightOperand down_op = weight_operand_of(wd.type);
        std::uint32_t* const ps = dstatus_all + 8U * std::size_t{l};
        std::uint32_t* const ds = ps + 4;
        const auto dev = [](const void* p, std::uint64_t bytes) {
            return a8::DeviceBytes{reinterpret_cast<std::uintptr_t>(p), bytes};
        };
        const std::uint32_t nk = c.top_k;
        const std::uint32_t local_e = tp.ep2.local_experts;
        const std::uint64_t K = nk, I = c.expert_ff, L = c.latent, n = R;
        const bool compact = strix::moe_core::expert_batch_decode::selected();
        const auto layout = compact ? a8::UnionPlanLayout::compact : a8::UnionPlanLayout::row_mask;
        const a8::ExpertRange range{tp.ep2.expert_first, tp.ep2.expert_end, c.experts};
        void* const plan_ptr = use_step_scratch ? static_cast<void*>(tp.ep2_plan) : static_cast<void*>(vr.uplan);
        const auto plan = dev(plan_ptr, compact ? a8::compact_union_plan_bytes(R, nk, local_e)
                                                : strix::moe::expert_union::plan_bytes);
        void* const codes_p = use_step_scratch ? static_cast<void*>(pcodes) : static_cast<void*>(vr.ucodes);
        void* const deltas_p = use_step_scratch ? static_cast<void*>(pdeltas) : static_cast<void*>(vr.udeltas);
        void* const sums_p = use_step_scratch ? static_cast<void*>(psums) : static_cast<void*>(vr.usums);
        void* const pout_p = use_step_scratch ? static_cast<void*>(pout) : static_cast<void*>(vr.upout);
        void* const dcodes_p = use_step_scratch ? static_cast<void*>(dcodes) : static_cast<void*>(vr.udcodes);
        void* const ddeltas_p = use_step_scratch ? static_cast<void*>(ddeltas) : static_cast<void*>(vr.uddeltas);
        void* const dsums_p = use_step_scratch ? static_cast<void*>(dsums) : static_cast<void*>(vr.udsums);
        a8::Request rq;
        rq.enabled = true;
        rq.approved_numerical_identity = a8::numerical_identity_for_gate(gate_op);
        rq.input = a8::InputKind::fp32;
        rq.shape = {c.latent, c.expert_ff, local_e, nk, R};
        rq.gate_type = a8::ggml_type_of(gate_op);
        rq.up_type = a8::ggml_type_of(up_op);
        rq.gate_operand = gate_op;
        rq.up_operand = up_op;
        a8::Bindings b{dev(input, n * L * 4U), dev(wg.p, wg.bytes), dev(wu.p, wu.bytes), dev(row_ids, n * K * 4U),
                       dev(codes_p, n * L), dev(deltas_p, n * (L / 32U) * 4U), dev(sums_p, n * (L / 32U) * 4U),
                       dev(ps, 4U), dev(pout_p, n * K * 2U * I * 4U)};
        a8::enqueue_probe_union(rq, b, plan, s, layout, range);
        a8::DownRequest dq;
        dq.enabled = true;
        dq.approved_numerical_identity = a8::down_numerical_identity(down_op);
        dq.shape = {c.latent, c.expert_ff, local_e, nk};
        dq.weight_type = a8::ggml_type_of(down_op);
        dq.weight_operand = down_op;
        dq.swiglu_limit = c.swiglu_limit;
        dq.allow_graph_capture = true;
        a8::DownBindings db{dev(pout_p, n * K * 2U * I * 4U), dev(wd.p, wd.bytes), dev(row_ids, n * K * 4U),
                            dev(dcodes_p, n * K * I), dev(ddeltas_p, n * K * (I / 32U) * 4U),
                            dev(dsums_p, n * K * (I / 32U) * 4U), dev(raw_out, n * K * L * 4U), dev(ds, 4U), {0U, 0U}};
        a8::enqueue_down_activation_quantize_union(dq, db, R, plan, s, layout, range);
        a8::enqueue_down_rawdots_union(dq, db, R, plan, s, layout);
    }

    void sync_time(double& slot, std::chrono::steady_clock::time_point& mark) {
        if (!timing) return;
        check(hipStreamSynchronize(s), "timing sync");
        const auto now = std::chrono::steady_clock::now();
        slot += std::chrono::duration<double, std::milli>(now - mark).count();
        mark = now;
    }

    [[nodiscard]] std::pair<std::uint32_t, std::uint32_t> local_engram_ordinal_range() const noexcept {
        std::uint32_t begin = static_cast<std::uint32_t>(c.engram_layers.size()), count = 0U;
        for (std::uint32_t i = 0; i < c.engram_layers.size(); ++i) {
            if (c.engram_layers[i] >= first && c.engram_layers[i] < last) {
                if (count == 0U) begin = i;
                ++count;
            }
        }
        return {begin, count};
    }

    [[nodiscard]] htp::EngramShardPlan tp_engram_shard_plan() const {
        const bool ok = tp.engram_shard && tp.world == 2U && engram_async && !timing && engram_windows.empty() &&
                        first == 0U && last == c.layers && tp.engram_wire != nullptr && tp.engram_remote != nullptr &&
                        c.engram_layers.size() <= tp_engram_ex.local_host.size();
        return htp::make_engram_shard_plan(c.engram_layers, tp.rank, tp.world, ok);
    }

    [[nodiscard]] std::uint64_t engram_wait_seq(const strix::engram::StepPrefetch::Scope& scope,
                                                std::uint32_t ordinal) const noexcept {
        if (tp_engram_ex.active &&
            ((tp_engram_ex.exchanged_mask | tp_engram_ex.waited_mask) & (1U << ordinal)) != 0U) {
            return 0U;
        }
        return scope.wait_seq(ordinal);
    }

    [[nodiscard]] strix::engram::StepPrefetch::BonusKey make_engram_bonus_key(
        std::uint32_t position, std::span<const std::uint32_t> prefix_tokens, std::uint32_t tok,
        std::uint32_t ord_begin, std::uint32_t ord_count, std::uint32_t ord_step = 1U) const noexcept {
        strix::engram::StepPrefetch::BonusKey key{};
        key.position = position;
        key.ord_begin = ord_begin;
        key.ord_count = ord_count;
        key.ord_step = ord_step;
        const std::uint32_t max_n = std::min<std::uint32_t>(std::max<std::uint32_t>(1U, c.ngram), 8U);
        const std::uint32_t n = std::min<std::uint32_t>(position, max_n - 1U) + 1U;
        key.ngram_len = n;
        for (std::uint32_t k = 0; k + 1U < n; ++k) {
            const std::uint32_t idx = position + 1U - n + k;
            const std::uint32_t raw = idx < prefix_tokens.size() ? prefix_tokens[idx] : c.pad_token;
            key.tail[k] = engram_token_at(idx, raw);
        }
        key.tail[n - 1U] = engram_token_at(position, tok);
        return key;
    }

    void cancel_bonus_engram() noexcept {
        engram_prefetch.cancel_bonus(engram_reader.get());
    }

    void maybe_prefetch_bonus_engram(std::uint32_t p, std::uint32_t tok) {
        if (!engram_async || timing || !engram_windows.empty() || vr.rows != 0U ||
            p != pos || tok >= c.vocab || engram_position_off(p, tok) || c.engram_layers.empty())
            return;
        const auto shard = tp_engram_shard_plan();
        std::uint32_t ord_begin = 0U, ord_count = 0U, ord_step = 1U;
        if (shard.active) {
            ord_begin = shard.local_ordinals.front();
            ord_count = static_cast<std::uint32_t>(shard.local_ordinals.size());
            ord_step = 2U;
        } else {
            std::tie(ord_begin, ord_count) = local_engram_ordinal_range();
        }
        if (ord_count == 0U) return;
        ensure_engram_reader();
        if (!engram_reader) return;
        const auto key = make_engram_bonus_key(p, tokens, tok, ord_begin, ord_count, ord_step);
        const std::uint32_t heads = c.engram_heads();
        const std::span<const std::uint32_t> tail(key.tail.data(), key.ngram_len);
        std::vector<std::uint64_t> row_ids(heads);
        std::vector<strix::engram::RowRequest> req;
        req.reserve(std::size_t{ord_count} * heads);
        for (std::uint32_t k = 0; k < ord_count; ++k)
            fill_engram_requests(tail, key.ngram_len - 1U, ord_begin + k * ord_step, row_ids, req);
        engram_prefetch.start_bonus(*engram_reader, key, heads, engram_raw_row_bytes(), std::move(req));
    }

    [[nodiscard]] strix::engram::StepPrefetch::Scope start_step_engram_async(std::uint32_t q, bool& preloaded) {
        preloaded = false;
        tp_engram_ex.reset();
        if (!engram_async || c.engram_layers.empty() || engram_position_off(q, tokens[q])) {
            cancel_bonus_engram();
            return {};
        }
        const auto shard = tp_engram_shard_plan();
        std::uint32_t ord_begin = 0U, ord_count = 0U, ord_step = 1U;
        if (shard.active) {
            ord_begin = shard.local_ordinals.front();
            ord_count = static_cast<std::uint32_t>(shard.local_ordinals.size());
            ord_step = 2U;
        } else {
            std::tie(ord_begin, ord_count) = local_engram_ordinal_range();
        }
        if (ord_count == 0U) {
            cancel_bonus_engram();
            return {};
        }
        ensure_engram_reader();
        if (!engram_reader) {
            cancel_bonus_engram();
            return {};
        }
        const std::uint32_t heads = c.engram_heads();
        const std::size_t rb = engram_raw_row_bytes();
        const std::size_t slot = std::size_t{heads} * rb;
        strix::engram::StepPrefetch::StepPlan plan;
        plan.reader = engram_reader.get();
        plan.rows = 1U;
        plan.heads = heads;
        plan.raw_row_bytes = rb;
        plan.speculative = false;
        plan.ordinals.reserve(ord_count);
        for (std::uint32_t k = 0; k < ord_count; ++k) {
            const std::uint32_t ord = ord_begin + k * ord_step;
            std::uint8_t* const dst = engram_stage + std::size_t{ord} * slot;
            plan.ordinals.push_back({ord, dst, slot});
            if (shard.active) tp_engram_ex.local_host[ord] = dst;
        }
        if (shard.active) {
            tp_engram_ex.active = true;
            tp_engram_ex.rows = 1U;
            tp_engram_ex.ord_bytes = slot;
            tp_engram_ex.plan = shard;
        }
        const auto key = make_engram_bonus_key(q, std::span<const std::uint32_t>(tokens.data(), q), tokens[q],
                                               ord_begin, ord_count, ord_step);
        if (engram_prefetch.consume_bonus(key, plan.ordinals, slot, engram_reader.get())) {
            engram_reader->commit_speculative(1U);
            preloaded = true;
            return {};
        }
        auto& row_ids = engram_row_ids;
        row_ids.resize(heads);
        const std::span<const std::uint32_t> tail(key.tail.data(), key.ngram_len);
        plan.stage1_requests.reserve(heads);
        fill_engram_requests(tail, key.ngram_len - 1U, ord_begin, row_ids, plan.stage1_requests);
        if (ord_count > 1U) {
            plan.stage2_requests.reserve(std::size_t{ord_count - 1U} * heads);
            for (std::uint32_t k = 1U; k < ord_count; ++k)
                fill_engram_requests(tail, key.ngram_len - 1U, ord_begin + k * ord_step, row_ids, plan.stage2_requests);
        }
        if (!engram_ready) engram_ready.emplace();
        preloaded = true;
        return engram_prefetch.start(
            std::move(plan),
            [this](std::uint64_t seq) { engram_ready->publish(seq); },
            [this] { if (s) (void)hipStreamSynchronize(s); });
    }

    void engram(std::uint32_t l, std::uint32_t ordinal, float* x,
                bool speculative = false, std::uint32_t spec_token_index = 0U,
                bool preloaded = false, std::uint64_t wait_seq = 0U) {
        const auto q = pos;
        if (engram_position_off(q, tokens[q])) return;  // masked position: the Engram output is zero
        const std::size_t rb = engram_raw_row_bytes();
        const std::size_t slot = std::size_t{c.engram_heads()} * rb;
        const bool remote_ready = tp_engram_ex.active && (tp_engram_ex.exchanged_mask & (1U << ordinal)) != 0U;
        const std::uint8_t* rows_dev = erows;
        if (remote_ready) {
            rows_dev = tp.engram_remote + std::size_t{ordinal} * tp.engram_remote_stride;
        } else {
            const std::span<std::uint8_t> host(engram_stage + std::size_t{ordinal} * slot, slot);
            if (preloaded) {
                if (wait_seq != 0U) engram_ready->wait_on_stream(s, wait_seq);
            } else {
                auto& rows = engram_row_ids;
                auto& req = engram_row_requests;
                rows.resize(c.engram_heads());
                req.clear();
                const auto key = make_engram_bonus_key(q, std::span<const std::uint32_t>(tokens.data(), q), tokens[q], ordinal, 1U, 1U);
                fill_engram_requests(std::span<const std::uint32_t>(key.tail.data(), key.ngram_len), key.ngram_len - 1U, ordinal, rows, req);
                // pinned slot of this Engram ordinal: the copy never waits for the stream, so the host read overlaps the GPU's work
                const std::size_t bytes = rows.size() * rb;
                if (bytes > slot) throw std::runtime_error("hy4 hip forward: Engram rows exceed the staging slot");
                ensure_engram_reader();
                if (speculative) engram_reader->read_speculative(req, host, c.engram_heads(), spec_token_index);
                else engram_reader->read(req, host);
            }
            check(hipMemcpyAsync(erows, host.data(), host.size(), hipMemcpyHostToDevice, s), "engram rows upload");
        }
        strix::engram::RowPrepView pv;
        pv.form = strix::engram::RowPrepForm::head_rms_bf16;
        pv.fmt = engram_row_format;
        pv.rows = rows_dev;
        pv.row_count = c.engram_heads();
        pv.out = e;
        pv.norm_weight = t(blk(l, "engram_lookup_norm.weight")).f();
        pv.heads = c.engram_heads();
        pv.eps = c.engram_norm_eps;
        enqueue_engram_head_rms(pv);
        const auto width = c.engram_heads() * c.engram_dim;
        linear(blk(l, "engram_kv.weight"), e, width, 5U * c.hidden, kvout, true, t(blk(l, "engram_kv_b.weight")).f());
        strix::engram::InjectView iv;
        iv.form = strix::engram::InjectForm::normalized_bf16;
        iv.stream = x;
        iv.kv = kvout;
        iv.w0 = t(blk(l, "engram_gate.weight")).f();
        iv.w1 = engram_w1.at(l);
        iv.rows = 1;
        iv.hidden = c.hidden;
        iv.copies = 4;
        iv.eps = c.engram_norm_eps;
        strix::engram::hip::enqueue_inject<strix::engram::InjectForm::normalized_bf16>(iv, s);
        check(hipGetLastError(), "engram launch");
    }

    const Tensor& tensor_of(std::uint32_t l, const char* name, std::uint32_t type, std::uint64_t bytes) const {
        const auto& x = t(blk(l, name));
        if (x.type != type || x.bytes != bytes) throw std::runtime_error("hy4 hip forward: type / shape of " + blk(l, name));
        return x;
    }

    // Indexed layer, every position (also in the dense range): token key -> ring; at a group's 4th slot pool the group
    // (shared pool core), rotate the trailing 64 at its first slot (shared rope), store it in the group-key cache.
    void index_keys(std::uint32_t l, bool projected) {
        namespace dcr = strix::attn_core::cache_rows;
        if (!projected) linear(blk(l, "indexer.attn_k.weight"), xn, c.hidden, kIdxDim, ik);
        norm(ik, t(blk(l, "indexer.k_norm.weight")).f(), kIdxDim, c.rms_eps, ik);
        check(dcr::store_rows({ik, kIdxDim, dpos, 0U, 1U, tk_rows[l], tkeys[l], flag}, s), "token key store");
        index_group(l);
    }

    // The group a row closes (its position is the 4th slot of the group): pool the group's token keys (shared pool core),
    // rotate the trailing 64 at the group's first slot (shared rope), store it in the group-key cache. No-op for any other
    // row. Reads the position words of the bound row (RowBind in the verify rows form).
    void index_group(std::uint32_t l) {
        namespace dcr = strix::attn_core::cache_rows;
        namespace rp = strix::ops::rope;
        if (!rows::closes_group(pos, kIdxRatio)) return;
        constexpr std::uint64_t q8_square = std::uint64_t{kIdxDim} * (kIdxDim / 32U) * 34U;
        constexpr std::uint64_t bf16_square = std::uint64_t{kIdxDim} * kIdxDim * 2U;
        const auto& ape = tensor_of(l, "indexer_compressor_ape.weight", 0U, std::uint64_t{kIdxRatio} * kIdxDim * 4U);
        const auto& nw = tensor_of(l, "indexer_compressor_norm.weight", 0U, std::uint64_t{kIdxDim} * 4U);
        if (t(blk(l, "indexer_compressor_value.weight")).type == kTypeBf16) {  // the next-token block stores them BF16
            const auto& wv = tensor_of(l, "indexer_compressor_value.weight", kTypeBf16, bf16_square);
            const auto& wg = tensor_of(l, "indexer_compressor_gate.weight", kTypeBf16, bf16_square);
            const PoolViewOf<Bf16Ape> v{tkeys[l], tk_rows[l].ring, dpos + 2,
                                        Bf16Ape{reinterpret_cast<const std::uint16_t*>(wv.p), reinterpret_cast<const std::uint16_t*>(wg.p),
                                                ape.f(), nw.f(), c.rms_eps},
                                        pooled};
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(strix::attn_core::group_pool::pool_groups_kernel<PoolViewOf<Bf16Ape>>), dim3(1), dim3(kIdxDim), 0,
                               s, v);
        } else {
            const auto& wv = tensor_of(l, "indexer_compressor_value.weight", strix::hip_ggml::type_q8_0, q8_square);
            const auto& wg = tensor_of(l, "indexer_compressor_gate.weight", strix::hip_ggml::type_q8_0, q8_square);
            const PoolView v{tkeys[l], tk_rows[l].ring, dpos + 2, Q8Ape{wv.p, wg.p, ape.f(), nw.f(), c.rms_eps}, pooled};
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(strix::attn_core::group_pool::pool_groups_kernel<PoolView>), dim3(1), dim3(kIdxDim), 0, s, v);
        }
        check(hipGetLastError(), "group pool launch");
        const auto [cs_idx, sn_idx] = rope_tables_for_slot(bound, true, pos / kIdxRatio * kIdxRatio,
                                                           pos / kIdxRatio * kIdxRatio + 1U);
        rp::launch<rp::Round::bf16>({pooled, 1U, 1U, kIdxDim, kIdxDim, kIdxDim / 2U, kIdxDim / 4U, cs_idx, sn_idx, dpos + 1, false}, s);
        check(dcr::store_rows({pooled, kIdxDim, dpos + 2, 0U, 1U, {kIdxDim, 0U}, gkeys[l], flag}, s), "group key store");
    }

    // Indexed layer past the dense range: query (q_resid = the normalised q_a), head weights, EXACT score scan of the
    // closed groups, G6 select -> ilist / list_n (511 groups + the own group's slots up to pos, ascending).
    // `slot`: where the list goes when no DFly2 capture slot takes it (default: the one shared ilist / list_n).
    auto index_select(std::uint32_t l, bool retain_for_draft, std::pair<std::uint32_t*, std::uint32_t*> slot = {})
        -> std::pair<std::uint32_t*, std::uint32_t*> {
        namespace rp = strix::ops::rope;
        namespace gs = strix::attn_core::group_scan;
        linear(blk(l, "indexer.attn_q_b.weight"), qa, c.q_lora, kIdxHeads * kIdxDim, iq);
        const auto [cs_idx, sn_idx] = rope_tables_for_slot(bound, true, pos, pos + 1U);
        rp::launch<rp::Round::bf16>({iq, 1U, kIdxHeads, kIdxHeads * kIdxDim, kIdxDim, kIdxDim / 2U, kIdxDim / 4U, cs_idx, sn_idx, dpos, false}, s);
        linear(blk(l, "indexer.proj.weight"), xn, c.hidden, kIdxHeads, hwraw, false);
        check(hipMemsetAsync(hist0, 0, 256U * sizeof(std::uint32_t), s), "score histogram clear");
        const unsigned P = gi::visible_groups(preset::indexer, pos);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gs::score_kernel<ScanView>), dim3((P + gs::kThreads - 1U) / gs::kThreads, 1U), dim3(gs::kThreads),
                           0, s, ScanRows{gkeys[l], dpos}, static_cast<const float*>(iq), static_cast<const float*>(hwraw), skeys,
                           group_cap, hist0);
        check(hipGetLastError(), "group score launch");
        if (slot.first == nullptr) slot = {ilist, list_n};
        auto out = retain_for_draft ? dfly_capture_output(l, pos) : slot;
        if (out.first == ilist) out = slot;
        const auto [list, count] = out;
        strix::attn_core::group_select::enqueue_select<SelectView>(strix::attn_core::group_select::PositionRows{dpos}, 1U, skeys, group_cap,
                                                                  hist0, list, count, s);
        check(hipGetLastError(), "group select launch");
        return {list, count};
    }

    void attention(std::uint32_t l) {  // xn -> f (with enable_tp: this rank's heads, o and o_proj rows joined)
        const std::uint32_t H = heads_of(l), qk = c.qk_head(), kl = c.kv_lora, rope = c.qk_rope, vd = c.v_head;
        const bool idx = indexed_of(l);
        if (idx ? H != 32U : H != 64U) throw std::runtime_error("hy4 hip forward: head count outside the flash presets");
        const std::uint32_t row = kl + rope;
        const bool par = tp.world == 2U;
        const auto hs = share(H);  // this rank's heads [h0, h0 + Hs)
        const auto h0 = static_cast<std::uint32_t>(hs.first), Hs = static_cast<std::uint32_t>(hs.count);
        const htp::Range gate_rows{std::size_t{h0} * vd, std::size_t{Hs} * vd};
        bool grouped = false;
        // decode_iu4 / decode_q6: a part with an IU4 copy runs alone (linear_rows -> the stock site reads the copy), and the
        // grouped launch is formed only when all its parts read the same weights kind (groupable).
        const bool same_kind =
            idx ? groupable({blk(l, "attn_gate.weight"), blk(l, "attn_q_a.weight"), blk(l, "attn_kv_a_mqa.weight"),
                             blk(l, "indexer.attn_k.weight")})
                : groupable({blk(l, "attn_gate.weight"), blk(l, "attn_q_a.weight"), blk(l, "attn_kv_a_mqa.weight")});
        if (attn_group && same_kind) {
            const GroupPart gate_part{blk(l, "attn_gate.weight"), H * vd, gate_rows, gate};
            const GroupPart qa_part{blk(l, "attn_q_a.weight"), c.q_lora, {0U, c.q_lora}, qa};
            const GroupPart kv_part{blk(l, "attn_kv_a_mqa.weight"), row, {0U, row}, ckv};
            if (idx) {
                const GroupPart index_part{blk(l, "indexer.attn_k.weight"), kIdxDim, {0U, kIdxDim}, ik};
                grouped = try_linear_group(xn, c.hidden, {gate_part, qa_part, kv_part, index_part});
            } else {
                grouped = try_linear_group(xn, c.hidden, {gate_part, qa_part, kv_part});
            }
        }
        if (!grouped) {
            linear_rows(blk(l, "attn_gate.weight"), xn, c.hidden, H * vd, gate_rows, gate);
            linear(blk(l, "attn_q_a.weight"), xn, c.hidden, c.q_lora, qa);
        }
        norm(qa, t(blk(l, "attn_q_a_norm.weight")).f(), c.q_lora, c.rms_eps, qa);
        linear_rows(blk(l, "attn_q_b.weight"), qa, c.q_lora, H * qk, {std::size_t{h0} * qk, std::size_t{Hs} * qk}, qv);
        const auto [cs, sn] = rope_tables_for_slot(bound, idx, pos, pos + 1U);
        strix::ops::rope::launch<strix::ops::rope::Round::bf16>(
            {qv + std::size_t{h0} * qk, 1U, Hs, H * qk, qk, c.qk_nope, rope / 2U, cs, sn, dpos, false}, s);
        if (!grouped) linear(blk(l, "attn_kv_a_mqa.weight"), xn, c.hidden, row, ckv);
        norm(ckv, t(blk(l, "attn_kv_a_norm.weight")).f(), kl, c.rms_eps, ckv);
        strix::ops::rope::launch<strix::ops::rope::Round::bf16>({ckv, 1U, 1U, row, row, kl, rope / 2U, cs, sn, dpos, false}, s);
        namespace dcr = strix::attn_core::cache_rows;
        check(dcr::store_rows({ckv, row, dpos, 0U, 1U, latent_rows[l], latent[l], flag}, s), "latent row store");
        if (idx) index_keys(l, grouped);
        // absorbed query: q_lat[h] = K_b[h] q_nope[h] (rows of qk_nope), then the rope tail, as the bf16 operand image
        const auto& kb = t(blk(l, "attn_k_b.weight"));
        const auto kb_head = row_bytes(kb.type, c.qk_nope) * kl;
        const std::size_t q0 = std::size_t{h0} * qk, r0 = std::size_t{h0} * row, l0 = std::size_t{h0} * kl, v0 = std::size_t{h0} * vd;
        if (kb.type == 8U)  // Q8_0: one launch
            strix::q8_rows::launch_heads_f32(kb.p + h0 * kb_head, Hs, c.qk_nope, kl, qv + q0, qk, qfull + r0, row, s);
        else  // one grouped launch over this rank's heads
            linear_groups(kb.p + h0 * kb_head, kb.type, kb_head, Hs, nullptr, Hs, qv + q0, qk, c.qk_nope, kl, qfull + r0, row);
        check(hipMemcpy2DAsync(qfull + r0 + kl, row * 4U, qv + q0 + c.qk_nope, qk * 4U, rope * 4U, Hs, hipMemcpyDeviceToDevice, s),
              "q rope copy");
        check(dcr::store_rows({qfull + r0, row, nullptr, h0, Hs, {row, 0U}, qt, flag}, s), "query operand image");
        const float* sinks = t(blk(l, "attn_sinks.weight")).f() + h0;
        const std::uint16_t* qs = qt + r0;  // this rank's heads of the operand image (one group: row 0 of the launch)
        float* const os = olat + l0;
        const std::uint32_t keys = pos + 1U;
        // the flash over this rank's heads: one node = every group; a share = one 16-head tile (indexed) or one of the
        // two 32-head groups (sliding) as row 0 of the same kernels
        const auto dsa = [&](const std::uint32_t* lists, const std::uint32_t* counts, unsigned stride, unsigned max_keys) {
            if (par) {
                DsaHalfPolicy::Args a{latent[l], lists, counts, stride, 0U, 0U, 0U, qs, sinks, os};
                strix::attn_core::sparse::launch_flash_rows<DsaHalfPolicy, 32U>(a, 1U, s, max_keys);
            } else {
                DsaPolicy::Args a{latent[l], lists, counts, stride, 0U, 0U, 0U, qs, sinks, os};
                strix::attn_core::sparse::launch_flash_rows<DsaPolicy, 32U>(a, DsaSpec::kGroups, s, max_keys);
            }
        };
        if (idx && gi::dense(preset::indexer, pos)) {  // every closed group selected: the causal prefix
            stage->list_n[l] = keys;  // pinned slot per layer (async copy, no wait)
            check(hipMemcpyAsync(list_n, &stage->list_n[l], 4, hipMemcpyHostToDevice, s), "list length");
            dsa(iota, list_n, context, keys);
        } else if (idx) {
            const auto [list, count] = index_select(l, static_cast<bool>(nx.sink) || df.on);
            dsa(list, count, kIndexListStride, index_list_tokens(pos));
        } else {
            const auto ring = latent_rows[l].ring;
            SwaPolicy::Args a{latent[l], nullptr, nullptr, 0U, pos, c.window, ring - 1U, qs, sinks, os};
            strix::attn_core::sparse::launch_flash_rows<SwaPolicy, 32U>(a, par ? 1U : SwaSpec::kGroups, s, std::min(keys, c.window));
        }
        check(hipGetLastError(), "flash launch");
        const auto& vb = t(blk(l, "attn_v_b.weight"));
        const auto vb_head = row_bytes(vb.type, kl) * vd;
        if (vb.type == 8U) strix::q8_rows::launch_heads_f32(vb.p + h0 * vb_head, Hs, kl, vd, olat + l0, kl, o + v0, vd, s);  // Q8_0: one launch
        else  // one grouped launch over this rank's heads
            linear_groups(vb.p + h0 * vb_head, vb.type, vb_head, Hs, nullptr, Hs, olat + l0, kl, kl, vd, o + v0, vd);
        glu::launch_epilogue<glu::Round::bf16>(o + v0, nullptr, Hs * vd, std::size_t{Hs} * vd, o + v0, s);
        glu::launch_sigmoid_gate<glu::DeclaredExp, glu::Round::bf16>(o + v0, gate + v0, std::size_t{Hs} * vd, o + v0, s);
        const bool ar85 = par && tp.ar85.active && l < c.layers;
        if (ar85) {
            linear_col_split(tp.ar85_attn_out[l], o + v0, 1U, f);
            tp_allreduce_hidden(f, f, 1U, -1, tp_ar85_layer_bytes(1U, l));
        } else {
            const auto fr = share(c.hidden);
            if (par) tp_join(o, std::size_t{Hs} * vd, fr.count);  // o = [rank 0 heads | rank 1 heads]: the one-node o
            linear_rows(blk(l, "attn_output.weight"), o, H * vd, c.hidden, fr, f);
            if (par) tp_join(f, fr.count);
        }
        norm(f, t(blk(l, "post_attention_norm.weight")).f(), c.hidden, c.rms_eps, f);
        check(hipGetLastError(), "attention launch");
    }

    // Routed experts of a BF16 block (the next-token block; the oracle's order, hy4_host_ref ffn): the device route's ids
    // stay on the device: the shared grouped dense rows read them (no host read, no sync): g, u = W[ids[k]] z for the
    // top_k slices (one launch each, BF16 outputs), act = swiglu(g, u, swiglu_limit), rawdots[k] = W_d[ids[k]] act[k]
    // (one launch; rounded by the caller's epilogue). 3 launches; every output bitwise equal to its per-expert linear().
    // A routed id outside the experts writes NaN (caught by the non-finite checks downstream).
    // One row's experts: zr = its routed_down output [latent], idr = its device top-k ids, raw = its [K][latent] down outputs
    // (the decode step: z / ids / rawdots; the rows form: row r of vr.z / vr.ids / vr.rawdots).
    // kslots: the slots this call runs (0 = all top_k; a TP rank: its top_k / 2 slots, idr = its first slot's id): each slot's
    // slices are independent groups of the same launches, so a slot row is bitwise the one-node row.
    void experts_dense(const Tensor& wg, const Tensor& wu, const Tensor& wd, const float* zr, const std::uint32_t* idr, float* raw,
                       std::uint32_t kslots = 0U) {
        const std::uint32_t K = kslots ? kslots : c.top_k, I = c.expert_ff, L = c.latent;
        if (K > c.top_k) throw std::logic_error("hy4 hip forward: BF16 expert slots above top_k");
        if (!nx.act) throw std::logic_error("hy4 hip forward: BF16 experts without the next-token workspace");
        if (wu.type != wg.type || wd.type != wg.type) throw std::runtime_error("hy4 hip forward: mixed BF16 expert types");
        const std::uint64_t gate_slice = row_bytes(wg.type, L) * I, down_slice = row_bytes(wd.type, I) * L;
        if (wg.bytes != gate_slice * c.experts || wu.bytes != gate_slice * c.experts || wd.bytes != down_slice * c.experts)
            throw std::runtime_error("hy4 hip forward: BF16 expert shapes");
        float* const gk = pout;                        // [K][I]
        float* const uk = pout + std::size_t{K} * I;   // [K][I]
        linear_groups(wg.p, wg.type, gate_slice, c.experts, idr, K, zr, 0U, L, I, gk, I);
        linear_groups(wu.p, wu.type, gate_slice, c.experts, idr, K, zr, 0U, L, I, uk, I);
        glu::launch_epilogue<glu::Round::bf16>(pout, nullptr, 2U * std::size_t{K} * I, 2U * std::size_t{K} * I, pout, s);  // BF16 Linear outputs
        glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(gk, uk, std::size_t{K} * I, c.swiglu_limit, nx.act, s);
        linear_groups(wd.p, wd.type, down_slice, c.experts, idr, K, nx.act, I, I, L, raw, L);
        check(hipGetLastError(), "BF16 experts launch");
    }

    // FFN input group of layer l (glu::Q8RowsGluPair, see above): [plain member ->] plain_out, gate / up -> act = swiglu (one launch). Falls back to
    // one linear() per member + the swiglu launch when STRIX_DECODE_FUSE=0 or a member is not a plain Q8_0 Linear (a FAST class
    // that replaces a member's weights takes this fallback too).
    void ffn_input_group(std::uint32_t l, const char* plain, std::uint32_t plain_outputs, float* plain_out, const char* gate_name,
                         const char* up_name, std::uint32_t ff) {
        const std::uint32_t h = c.hidden;
        const std::string pn = plain ? blk(l, plain) : std::string(), gn = blk(l, gate_name), un = blk(l, up_name);
        const auto plain_ok = [&](const std::string& name, std::uint32_t outputs) {
            if (rot_dense.count(name) != 0U) return false;
            const auto& tw = t(name);
            if (tw.dims.at(0) != h || tw.bytes != row_bytes(tw.type, h) * outputs) throw std::runtime_error("hy4 hip forward: shape of " + name);
            return tw.type == 8U && strix::decode::original_q8_only(q6.sources, iu4.sources, {tw.p});
        };
        bool grouped = decode_fuse && store_epilogue && h % 32U == 0U && (plain_outputs % 2U) == 0U;
        if (plain) grouped = plain_ok(pn, plain_outputs) && grouped;
        grouped = plain_ok(gn, ff) && plain_ok(un, ff) && grouped;
        if (!grouped) {
            if (plain) linear(pn, xn, h, plain_outputs, plain_out);
            linear(gn, xn, h, ff, g);
            linear(un, xn, h, ff, up);
            glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(g, up, ff, glu::no_clamp, act, s);
            return;
        }
        const auto site = glu::q8_rows_glu_pair<glu::DeclaredExp, glu::Round::bf16>(xn, h, plain ? t(pn).p : nullptr, plain_outputs, plain_out,
                                                                              t(gn).p, t(un).p, ff, act, glu::no_clamp);
        strix::q8_rows::launch(site, false, s);
        check(hipGetLastError(), "ffn input group launch");
    }

    void ffn(std::uint32_t l) {  // xn -> f (with enable_tp: this rank's rows / slots, joined with the peer's)
        const std::uint32_t h = c.hidden;
        const bool par = tp.world == 2U;
        const bool ar85 = par && tp.ar85.active && l < c.layers;
        const bool ep2 = par && tp.ep2.active && l < c.layers;
        if (dense_of(l)) {
            const auto fr = share(c.dense_ff), hr = share(h);
            if (!par) {  // one node: gate / up -> act in one launch (ffn_input_group)
                ffn_input_group(l, nullptr, 0U, nullptr, "ffn_gate.weight", "ffn_up.weight", c.dense_ff);
            } else {
                linear_rows(blk(l, "ffn_gate.weight"), xn, h, c.dense_ff, fr, g);
                linear_rows(blk(l, "ffn_up.weight"), xn, h, c.dense_ff, fr, up);
                glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(g + fr.first, up + fr.first, fr.count, glu::no_clamp, act + fr.first, s);
            }
            if (ar85) {
                linear_col_split(tp.ar85_ffn_down[l], act + fr.first, 1U, f);
                const std::size_t next_b = (l + 1U < last) ? tp_ar85_bytes(1U) : 0U;
                tp_allreduce_hidden(f, f, 1U, static_cast<int>(l), next_b);
            } else {
                if (par) {
                    const bool piggy_down =
                        tp_engram_ex.active && htp::engram_exchange_pair_at_layer(tp_engram_ex.plan, l) >= 0;
                    const std::size_t down_next_bytes =
                        piggy_down ? htp::make_piggyback_layout(tp_join_bytes(hr.count), tp_engram_ex.ord_bytes).slot_bytes : 0U;
                    tp_join(act, fr.count, hr.count, down_next_bytes);
                }
                linear_rows(blk(l, "ffn_down.weight"), act, c.dense_ff, h, hr, f);
                if (par) tp_join_layer(f, hr.count, l);
            }
        } else {
            linear(blk(l, "ffn_gate_inp.weight"), xn, h, c.experts, rlog, false);
            strix::moe_core::enqueue_route_wave<preset::route, glu::DeclaredExp>(rlog, t(blk(l, "exp_probs_b.bias")).f(), ids, rw, 1U, s);
            strix::moe_core::route_tap(l, 1U, c.top_k, c.experts, ids, rw, s);  // FAST gate v2 tap (inactive: no copy)
            if (par) linear(blk(l, "ffn_routed_down.weight"), xn, h, c.latent, z);
            // one node: latent down -> z and the shared expert's gate / up -> act, one launch (the shared swiglu moves here)
            else ffn_input_group(l, "ffn_routed_down.weight", c.latent, z, "ffn_gate_shexp.weight", "ffn_up_shexp.weight", c.shared_ff);
            if (ep2) {
                expert_rows_ep2(l, 1U, ids, rawdots, z, true);
                const auto sr = share(c.shared_ff);
                if (ar85) {
                    a8::enqueue_combine_owned_bf16(rw, rawdots, ids, acc, 1U, c.top_k, c.latent,
                                                   tp.ep2.expert_first, tp.ep2.expert_end, true, s);
                    linear(blk(l, "ffn_routed_up.weight"), acc, c.latent, h, routed);
                    linear_rows(blk(l, "ffn_gate_shexp.weight"), xn, h, c.shared_ff, sr, g);
                    linear_rows(blk(l, "ffn_up_shexp.weight"), xn, h, c.shared_ff, sr, up);
                    glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(g + sr.first, up + sr.first, sr.count, glu::no_clamp, act, s);
                    linear_col_split(tp.ar85_ffn_down[l], act, 1U, shared);
                    strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(nullptr, routed, shared, f, 1U, s);
                    const std::size_t next_b = (l + 1U < last) ? tp_ar85_bytes(1U) : 0U;
                    tp_allreduce_hidden(f, f, 1U, static_cast<int>(l), next_b);
                } else {
                    const std::size_t ep2_slot = std::size_t{c.latent} + sr.count;
                    float* const acc_mine = tp.moe + std::size_t{tp.rank} * ep2_slot;
                    float* const act_mine = acc_mine + c.latent;
                    a8::enqueue_combine_owned_bf16(rw, rawdots, ids, acc_mine, 1U, c.top_k, c.latent,
                                                   tp.ep2.expert_first, tp.ep2.expert_end, true, s);
                    linear_rows(blk(l, "ffn_gate_shexp.weight"), xn, h, c.shared_ff, sr, g);
                    linear_rows(blk(l, "ffn_up_shexp.weight"), xn, h, c.shared_ff, sr, up);
                    glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(g + sr.first, up + sr.first, sr.count, glu::no_clamp,
                                                                           act_mine, s);
                    tp_join_layer(tp.moe, ep2_slot, l);
                    check(hipMemcpy2DAsync(act, sr.count * 4U, tp.moe + c.latent, ep2_slot * 4U, sr.count * 4U, 2U,
                                           hipMemcpyDeviceToDevice, s),
                          "shared activation join (ep2)");
                    strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 1536U>(
                        nullptr, tp.moe, tp.moe + ep2_slot, acc, 1U, s);
                    linear(blk(l, "ffn_routed_up.weight"), acc, c.latent, h, routed);
                    linear(blk(l, "ffn_down_shexp.weight"), act, c.shared_ff, h, shared);
                    strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(nullptr, routed, shared, f, 1U, s);
                }
                norm(f, t(blk(l, "post_ffw_norm.weight")).f(), h, c.rms_eps, f);
                check(hipGetLastError(), "ffn launch (ep2)");
                return;
            }
            // routed slots of this rank (one node: all top_k into rawdots; a share: top_k / 2 at ids + first slot, written
            // into its tp::moe slot) and its shared-expert rows; one join leaves the 16 slot rows contiguous
            htp::MoeLayout m;
            m.slots = c.top_k;
            if (par) m = htp::moe(tp.rank, c.top_k, c.latent, c.shared_ff);
            float* const raw = (par && !ar85) ? tp.moe + m.raw_mine : rawdots;
            const std::uint32_t* const sid = ids + m.slot_first;
            const std::uint64_t K = m.slots, L = c.latent;
            if (w4a4_int4_decode_active(l)) {
                experts_decode_w4a4_row(l, z, sid, raw, static_cast<std::uint32_t>(K));
            } else if (!par && rot_moe_active(l)) {
                experts_rot_lut(l, 1U, z, sid, raw);
            } else {
                const auto& wg = t(blk(l, "ffn_gate_exps.weight"));
                const auto& wu = t(blk(l, "ffn_up_exps.weight"));
                const auto& wd = t(blk(l, "ffn_down_exps.weight"));
                // this layer's two status words (zeroed once per step, read once at the step end: no per-layer host sync)
                std::uint32_t* const ps = dstatus_all + 8U * std::size_t{l};
                std::uint32_t* const ds = ps + 4;
                const auto dev = [](const void* p, std::uint64_t bytes) { return a8::DeviceBytes{reinterpret_cast<std::uintptr_t>(p), bytes}; };
                if (wg.type == kTypeBf16 || wg.type == 8U) {  // next-token block (BF16 or compact Q8_0)
                    experts_dense(wg, wu, wd, z, sid, raw, static_cast<std::uint32_t>(K));  // a TP rank: its 8 slots into its tp::moe slot
                } else {
                    const a8::WeightOperand gate_op = weight_operand_of(wg.type);
                    const a8::WeightOperand up_op = weight_operand_of(wu.type);
                    const a8::WeightOperand down_op = weight_operand_of(wd.type);
                    if (int4_g128_fp32_ref && gate_op == a8::WeightOperand::int4_g128 &&
                        up_op == a8::WeightOperand::int4_g128 && down_op == a8::WeightOperand::int4_g128) {
                        const a8::Int4G128Fp32RefShape rs{c.latent, c.expert_ff, c.experts, static_cast<std::uint32_t>(K), 1U};
                        const a8::Int4G128Fp32RefBindings rb{z, wg.p, wu.p, wd.p, sid, nullptr, pout, raw, nullptr, ps};
                        a8::enqueue_int4_g128_fp32_reference(rs, a8::InputKind::fp32, c.swiglu_limit, rb, s);
                    } else {
                        const std::uint64_t I = c.expert_ff;
                        a8::Request rq;
                        rq.enabled = true;
                        rq.approved_numerical_identity = a8::numerical_identity_for_gate(gate_op);
                        rq.input = a8::InputKind::fp32;
                        rq.shape = {c.latent, c.expert_ff, c.experts, static_cast<std::uint32_t>(K), 1U};
                        rq.gate_type = a8::ggml_type_of(gate_op);
                        rq.up_type = a8::ggml_type_of(up_op);
                        rq.gate_operand = gate_op;
                        rq.up_operand = up_op;
                        a8::Bindings b{dev(z, L * 4U), dev(wg.p, wg.bytes), dev(wu.p, wu.bytes), dev(sid, K * 4U), dev(pcodes, L),
                                       dev(pdeltas, L / 32U * 4U), dev(psums, L / 32U * 4U), dev(ps, 4U), dev(pout, K * 2U * I * 4U)};
                        a8::enqueue_probe(rq, b, s);
                        a8::DownRequest dq;
                        dq.enabled = true;
                        dq.approved_numerical_identity = a8::down_numerical_identity(down_op);
                        dq.shape = {c.latent, c.expert_ff, c.experts, static_cast<std::uint32_t>(K)};
                        dq.weight_type = a8::ggml_type_of(down_op);
                        dq.weight_operand = down_op;
                        dq.swiglu_limit = c.swiglu_limit;
                        dq.allow_graph_capture = true;
                        a8::DownBindings db{dev(pout, K * 2U * I * 4U), dev(wd.p, wd.bytes), dev(sid, K * 4U), dev(dcodes, K * I),
                                            dev(ddeltas, K * I / 32U * 4U), dev(dsums, K * I / 32U * 4U), dev(raw, K * L * 4U),
                                            dev(ds, 4U), {0U, 0U}};
                        a8::enqueue_down_activation_quantize(dq, db, s);
                        a8::enqueue_down_rawdots(dq, db, s);
                    }
                }
            }
            if (ar85) {
                // AllReduce85Plan: local 8-slot pre-combine + routed_up + column-split shared_down -> 1 [1, hidden] AllReduce.
                if (decode_fuse)
                    strix::moe_core::enqueue_combine_rounded_eo<strix::moe::CombineForm::bf16_steps, 8U, 1536U>(
                        rw + m.slot_first, raw, nullptr, acc, 1U, s);
                else {
                    glu::launch_epilogue<glu::Round::bf16>(raw, nullptr, L, K * L, raw, s);
                    strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 8U, 1536U>(
                        rw + m.slot_first, raw, nullptr, acc, 1U, s);
                }
                linear(blk(l, "ffn_routed_up.weight"), acc, c.latent, h, routed);
                const auto sr = share(c.shared_ff);
                linear_rows(blk(l, "ffn_gate_shexp.weight"), xn, h, c.shared_ff, sr, g);
                linear_rows(blk(l, "ffn_up_shexp.weight"), xn, h, c.shared_ff, sr, up);
                glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(g + sr.first, up + sr.first, sr.count, glu::no_clamp, act, s);
                linear_col_split(tp.ar85_ffn_down[l], act, 1U, shared);
                strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(nullptr, routed, shared, f, 1U, s);
                const std::size_t next_b = (l + 1U < last) ? tp_ar85_bytes(1U) : 0U;
                tp_allreduce_hidden(f, f, 1U, static_cast<int>(l), next_b);
            } else {
                // each expert's down Linear output is its bf16 rounding: read so by the combine (decode_fuse, one launch fewer;
                // under tensor parallelism the peer's slots arrive unrounded and are rounded on the same read) or stored here.
                // The exact bfloat16 TP-join wire carries only bfloat16 words: a TP rank rounds its slots before the join
                // (the combine's rounding of a bfloat16 value is the identity: same bits as one node).
                if (!decode_fuse || (par && tp.bf16 && !tp.int8_wire)) glu::launch_epilogue<glu::Round::bf16>(raw, nullptr, L, K * L, raw, s);
                if (par) {  // shared gate/up rows of this rank into its slot, one join, the activation halves into act
                    const auto sr = share(c.shared_ff);
                    linear_rows(blk(l, "ffn_gate_shexp.weight"), xn, h, c.shared_ff, sr, g);
                    linear_rows(blk(l, "ffn_up_shexp.weight"), xn, h, c.shared_ff, sr, up);
                    glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(g + sr.first, up + sr.first, sr.count, glu::no_clamp,
                                                                          tp.moe + m.act_mine, s);
                    tp_join_layer(tp.moe, m.slot, l);
                    check(hipMemcpy2DAsync(act, sr.count * 4U, tp.moe + m.act_first, m.act_pitch * 4U, sr.count * 4U, 2U,
                                           hipMemcpyDeviceToDevice, s),
                          "shared activation join");
                }
                if (decode_fuse)
                    strix::moe_core::enqueue_combine_rounded_eo<strix::moe::CombineForm::bf16_steps, 16U, 1536U>(
                        rw, par ? tp.moe + m.raw_all : rawdots, nullptr, acc, 1U, s);
                else
                    strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 16U, 1536U>(
                        rw, par ? tp.moe + m.raw_all : rawdots, nullptr, acc, 1U, s);
                linear(blk(l, "ffn_routed_up.weight"), acc, c.latent, h, routed);
                linear(blk(l, "ffn_down_shexp.weight"), act, c.shared_ff, h, shared);
                strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(nullptr, routed, shared, f, 1U, s);
            }
        }
        norm(f, t(blk(l, "post_ffw_norm.weight")).f(), h, c.rms_eps, f);
        check(hipGetLastError(), "ffn launch");
    }

    // Segmented TP2 step FFN site: captures pre-collective (fused attn->ffn HC boundary + router/experts/shexp) and
    // post-collective (combine + routed_up + shexp_down + post_ffw_norm + fused ffn->next HC boundary) as separate HIP
    // graphs around the live collective boundary (compatible with Channel, usb4gpu, and L0/L10 Engram piggybacks;
    // bit-identical to eager TP2 ffn()).
    void run_step_ffn_tp(std::uint32_t l, VrowsGraphs::Programs* programs) {
        const std::size_t pre_stage = 2U * std::size_t{l - first};
        const std::size_t post_stage = pre_stage + 1U;
        const std::uint32_t h = c.hidden;
        const auto hc_in = [&] {
            hc_expand_mix_collapse_norm<kSub, kSub>(f, x0, mix, t(blk(l, "hc_ffn_fn.weight")).f(),
                                                    t(blk(l, "hc_ffn_base.weight")).f(),
                                                    t(blk(l, "hc_ffn_scale.weight")).f(),
                                                    t(blk(l, "ffn_norm.weight")).f(), 1U, x1, mix, partial, u, xn,
                                                    "hc expand+ffn");
        };
        const auto hc_out = [&] {
            norm(f, t(blk(l, "post_ffw_norm.weight")).f(), h, c.rms_eps, f);
            check(hipGetLastError(), "ffn launch");
            hc_step_ffn_out(l);
        };
        const bool ar85 = tp.ar85.active && l < c.layers;
        if (dense_of(l)) {
            const auto fr = share(c.dense_ff), hr = share(h);
            if (ar85) {
                run_vrows_stage(programs, pre_stage, [&] {
                    hc_in();
                    linear_rows(blk(l, "ffn_gate.weight"), xn, h, c.dense_ff, fr, g);
                    linear_rows(blk(l, "ffn_up.weight"), xn, h, c.dense_ff, fr, up);
                    glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(g + fr.first, up + fr.first, fr.count,
                                                                           glu::no_clamp, act + fr.first, s);
                    linear_col_split(tp.ar85_ffn_down[l], act + fr.first, 1U, f);
                });
                const std::size_t next_b = (l + 1U < last) ? tp_ar85_bytes(1U) : 0U;
                tp_allreduce_hidden(f, f, 1U, static_cast<int>(l), next_b);
                run_vrows_stage(programs, post_stage, hc_out);
                return;
            }
            run_vrows_stage(programs, pre_stage, [&] {
                hc_in();
                linear_rows(blk(l, "ffn_gate.weight"), xn, h, c.dense_ff, fr, g);
                linear_rows(blk(l, "ffn_up.weight"), xn, h, c.dense_ff, fr, up);
                glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(g + fr.first, up + fr.first, fr.count,
                                                                       glu::no_clamp, act + fr.first, s);
            });
            const bool piggy_down =
                tp_engram_ex.active && htp::engram_exchange_pair_at_layer(tp_engram_ex.plan, l) >= 0;
            const std::size_t down_next_bytes =
                piggy_down ? htp::make_piggyback_layout(tp_join_bytes(hr.count), tp_engram_ex.ord_bytes).slot_bytes : 0U;
            tp_join(act, fr.count, hr.count, down_next_bytes);
            linear_rows(blk(l, "ffn_down.weight"), act, c.dense_ff, h, hr, f);
            tp_join_layer(f, hr.count, l);
            run_vrows_stage(programs, post_stage, hc_out);
            return;
        }
        const htp::MoeLayout m = htp::moe(tp.rank, c.top_k, c.latent, c.shared_ff);
        const auto sr = share(c.shared_ff);
        const bool ep2 = tp.ep2.active && l < c.layers;
        if (ep2) {
            const std::size_t ep2_slot = std::size_t{c.latent} + sr.count;
            float* const acc_mine = ar85 ? acc : (tp.moe + std::size_t{tp.rank} * ep2_slot);
            float* const act_mine = ar85 ? act : (acc_mine + c.latent);
            run_vrows_stage(programs, pre_stage, [&] {
                hc_in();
                linear(blk(l, "ffn_gate_inp.weight"), xn, h, c.experts, rlog, false);
                strix::moe_core::enqueue_route_wave<preset::route, glu::DeclaredExp>(
                    rlog, t(blk(l, "exp_probs_b.bias")).f(), ids, rw, 1U, s);
                strix::moe_core::route_tap(l, 1U, c.top_k, c.experts, ids, rw, s);
                linear(blk(l, "ffn_routed_down.weight"), xn, h, c.latent, z);
                expert_rows_ep2(l, 1U, ids, rawdots, z, true);
                a8::enqueue_combine_owned_bf16(rw, rawdots, ids, acc_mine, 1U, c.top_k, c.latent,
                                               tp.ep2.expert_first, tp.ep2.expert_end, true, s);
                linear_rows(blk(l, "ffn_gate_shexp.weight"), xn, h, c.shared_ff, sr, g);
                linear_rows(blk(l, "ffn_up_shexp.weight"), xn, h, c.shared_ff, sr, up);
                glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(g + sr.first, up + sr.first, sr.count,
                                                                       glu::no_clamp, act_mine, s);
                if (ar85) {
                    linear(blk(l, "ffn_routed_up.weight"), acc, c.latent, h, routed);
                    linear_col_split(tp.ar85_ffn_down[l], act, 1U, shared);
                    strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(
                        nullptr, routed, shared, f, 1U, s);
                }
            });
            if (ar85) {
                const std::size_t next_b = (l + 1U < last) ? tp_ar85_bytes(1U) : 0U;
                tp_allreduce_hidden(f, f, 1U, static_cast<int>(l), next_b);
                run_vrows_stage(programs, post_stage, hc_out);
                return;
            }
            tp_join_layer(tp.moe, ep2_slot, l);
            run_vrows_stage(programs, post_stage, [&] {
                check(hipMemcpy2DAsync(act, sr.count * 4U, tp.moe + c.latent, ep2_slot * 4U, sr.count * 4U, 2U,
                                       hipMemcpyDeviceToDevice, s),
                      "shared activation join (ep2)");
                strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 1536U>(
                    nullptr, tp.moe, tp.moe + ep2_slot, acc, 1U, s);
                linear(blk(l, "ffn_routed_up.weight"), acc, c.latent, h, routed);
                linear(blk(l, "ffn_down_shexp.weight"), act, c.shared_ff, h, shared);
                strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(
                    nullptr, routed, shared, f, 1U, s);
                hc_out();
            });
            return;
        }
        run_vrows_stage(programs, pre_stage, [&] {
            hc_in();
            linear(blk(l, "ffn_gate_inp.weight"), xn, h, c.experts, rlog, false);
            strix::moe_core::enqueue_route_wave<preset::route, glu::DeclaredExp>(
                rlog, t(blk(l, "exp_probs_b.bias")).f(), ids, rw, 1U, s);
            strix::moe_core::route_tap(l, 1U, c.top_k, c.experts, ids, rw, s);
            linear(blk(l, "ffn_routed_down.weight"), xn, h, c.latent, z);
            float* const raw = ar85 ? rawdots : (tp.moe + m.raw_mine);
            const std::uint32_t* const sid = ids + m.slot_first;
            const std::uint64_t K = m.slots, L = c.latent;
            if (w4a4_int4_decode_active(l)) {
                experts_decode_w4a4_row(l, z, sid, raw, static_cast<std::uint32_t>(K));
            } else {
                const auto& wg = t(blk(l, "ffn_gate_exps.weight"));
                const auto& wu = t(blk(l, "ffn_up_exps.weight"));
                const auto& wd = t(blk(l, "ffn_down_exps.weight"));
                std::uint32_t* const ps = dstatus_all + 8U * std::size_t{l};
                std::uint32_t* const ds = ps + 4;
                const auto dev = [](const void* p, std::uint64_t bytes) {
                    return a8::DeviceBytes{reinterpret_cast<std::uintptr_t>(p), bytes};
                };
                if (wg.type == kTypeBf16 || wg.type == 8U) {
                    experts_dense(wg, wu, wd, z, sid, raw, static_cast<std::uint32_t>(K));
                } else {
                    const a8::WeightOperand gate_op = weight_operand_of(wg.type);
                    const a8::WeightOperand up_op = weight_operand_of(wu.type);
                    const a8::WeightOperand down_op = weight_operand_of(wd.type);
                    if (int4_g128_fp32_ref && gate_op == a8::WeightOperand::int4_g128 &&
                        up_op == a8::WeightOperand::int4_g128 && down_op == a8::WeightOperand::int4_g128) {
                        const a8::Int4G128Fp32RefShape rs{c.latent, c.expert_ff, c.experts, static_cast<std::uint32_t>(K), 1U};
                        const a8::Int4G128Fp32RefBindings rb{z, wg.p, wu.p, wd.p, sid, nullptr, pout, raw, nullptr, ps};
                        a8::enqueue_int4_g128_fp32_reference(rs, a8::InputKind::fp32, c.swiglu_limit, rb, s);
                    } else {
                        const std::uint64_t I = c.expert_ff;
                        a8::Request rq;
                        rq.enabled = true;
                        rq.approved_numerical_identity = a8::numerical_identity_for_gate(gate_op);
                        rq.input = a8::InputKind::fp32;
                        rq.shape = {c.latent, c.expert_ff, c.experts, static_cast<std::uint32_t>(K), 1U};
                        rq.gate_type = a8::ggml_type_of(gate_op);
                        rq.up_type = a8::ggml_type_of(up_op);
                        rq.gate_operand = gate_op;
                        rq.up_operand = up_op;
                        a8::Bindings b{dev(z, L * 4U), dev(wg.p, wg.bytes), dev(wu.p, wu.bytes), dev(sid, K * 4U),
                                       dev(pcodes, L), dev(pdeltas, L / 32U * 4U), dev(psums, L / 32U * 4U),
                                       dev(ps, 4U), dev(pout, K * 2U * I * 4U)};
                        a8::enqueue_probe(rq, b, s);
                        a8::DownRequest dq;
                        dq.enabled = true;
                        dq.approved_numerical_identity = a8::down_numerical_identity(down_op);
                        dq.shape = {c.latent, c.expert_ff, c.experts, static_cast<std::uint32_t>(K)};
                        dq.weight_type = a8::ggml_type_of(down_op);
                        dq.weight_operand = down_op;
                        dq.swiglu_limit = c.swiglu_limit;
                        dq.allow_graph_capture = true;
                        a8::DownBindings db{dev(pout, K * 2U * I * 4U), dev(wd.p, wd.bytes), dev(sid, K * 4U),
                                            dev(dcodes, K * I), dev(ddeltas, K * I / 32U * 4U), dev(dsums, K * I / 32U * 4U),
                                            dev(raw, K * L * 4U), dev(ds, 4U), {0U, 0U}};
                        a8::enqueue_down_activation_quantize(dq, db, s);
                        a8::enqueue_down_rawdots(dq, db, s);
                    }
                }
            }
            if (ar85) {
                if (decode_fuse)
                    strix::moe_core::enqueue_combine_rounded_eo<strix::moe::CombineForm::bf16_steps, 8U, 1536U>(
                        rw + m.slot_first, raw, nullptr, acc, 1U, s);
                else {
                    glu::launch_epilogue<glu::Round::bf16>(raw, nullptr, L, K * L, raw, s);
                    strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 8U, 1536U>(
                        rw + m.slot_first, raw, nullptr, acc, 1U, s);
                }
                linear(blk(l, "ffn_routed_up.weight"), acc, c.latent, h, routed);
                linear_rows(blk(l, "ffn_gate_shexp.weight"), xn, h, c.shared_ff, sr, g);
                linear_rows(blk(l, "ffn_up_shexp.weight"), xn, h, c.shared_ff, sr, up);
                glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(g + sr.first, up + sr.first, sr.count,
                                                                       glu::no_clamp, act, s);
                linear_col_split(tp.ar85_ffn_down[l], act, 1U, shared);
                strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(
                    nullptr, routed, shared, f, 1U, s);
            } else {
                if (!decode_fuse || (tp.bf16 && !tp.int8_wire))
                    glu::launch_epilogue<glu::Round::bf16>(raw, nullptr, L, K * L, raw, s);
                linear_rows(blk(l, "ffn_gate_shexp.weight"), xn, h, c.shared_ff, sr, g);
                linear_rows(blk(l, "ffn_up_shexp.weight"), xn, h, c.shared_ff, sr, up);
                glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(g + sr.first, up + sr.first, sr.count,
                                                                       glu::no_clamp, tp.moe + m.act_mine, s);
            }
        });
        if (ar85) {
            const std::size_t next_b = (l + 1U < last) ? tp_ar85_bytes(1U) : 0U;
            tp_allreduce_hidden(f, f, 1U, static_cast<int>(l), next_b);
            run_vrows_stage(programs, post_stage, hc_out);
            return;
        }
        tp_join_layer(tp.moe, m.slot, l);
        run_vrows_stage(programs, post_stage, [&] {
            check(hipMemcpy2DAsync(act, sr.count * 4U, tp.moe + m.act_first, m.act_pitch * 4U, sr.count * 4U, 2U,
                                   hipMemcpyDeviceToDevice, s),
                  "shared activation join");
            if (decode_fuse)
                strix::moe_core::enqueue_combine_rounded_eo<strix::moe::CombineForm::bf16_steps, 16U, 1536U>(
                    rw, tp.moe + m.raw_all, nullptr, acc, 1U, s);
            else
                strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 16U, 1536U>(
                    rw, tp.moe + m.raw_all, nullptr, acc, 1U, s);
            linear(blk(l, "ffn_routed_up.weight"), acc, c.latent, h, routed);
            linear(blk(l, "ffn_down_shexp.weight"), act, c.shared_ff, h, shared);
            strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(
                nullptr, routed, shared, f, 1U, s);
            hc_out();
        });
    }

    // Shared HC mix + collapse + RMSNorm (core/hc_collapse_rms.hpp when fused_hc and hidden == S.hidden; bit-identical
    // to enqueue_mixes + enqueue_collapse + rmsnorm_kernel<NormTraits, 256>, or rmsnorm_fused_kernel with ops/a8
    // NormStore when emit is active). Cuts 2 launches per site (168 per pass across 42 layers + 2 at the head).
    // Graph-capture safe.
    template <hcs::Spec S, class M>
    void hc_mix_collapse_norm(const float* stream, const float* fn, const float* base, const float* scale,
                              const float* gain, unsigned rows, M* mix_out, float* part_buf, float* tmp_u,
                              float* out, const char* tag, A8Slot* emit = nullptr) {
        a8_drop(out);
        const bool emit_a8 =
            emit != nullptr && pf_a8_producer && c.hidden % 32U == 0U && c.hidden <= emit->a8.pitch && rows <= rmax;
        if (fused_hc && c.hidden == S.hidden) {
            if (emit_a8) {
                const strix::ops::a8::NormStore st{emit->a8, S.hidden};
                check(hcc::enqueue_mix_collapse_rms<S, S.store, NormTraits, S.hidden>(
                          stream, fn, base, scale, rows, 1U, c.hc_eps, c.rms_eps, gain, c.rms_eps, mix_out, part_buf,
                          out, s, st),
                      tag);
                emit->x = out;
                emit->rows = rows;
                emit->width = c.hidden;
                return;
            }
            check(hcc::enqueue_mix_collapse_rms<S, S.store, NormTraits, S.hidden>(
                      stream, fn, base, scale, rows, 1U, c.hc_eps, c.rms_eps, gain, c.rms_eps, mix_out, part_buf,
                      out, s),
                  tag);
            return;
        }
        check(hcc::enqueue_mixes<S>(stream, fn, base, scale, rows, c.hidden, 1U, c.hc_eps, c.rms_eps, mix_out,
                                    part_buf, s),
              tag);
        check(hcc::enqueue_collapse<S>(stream, mix_out, rows, c.hidden, tmp_u, s), tag);
        if (rows == 1U && !emit_a8) norm(tmp_u, gain, c.hidden, c.rms_eps, out);
        else norm_rows(tmp_u, gain, c.hidden, rows, out, emit);
    }

    [[nodiscard]] bool is_engram_layer(std::uint32_t l) const noexcept {
        return std::find(c.engram_layers.begin(), c.engram_layers.end(), l) != c.engram_layers.end();
    }

    // Shared fused HC boundary (Strix S4: expand + next mix_partial + mix_final + collapse + RMSNorm,
    // core/hc_collapse_rms.hpp). Honors both STRIX_HY4_FUSED_HC (fused_hc) and STRIX_HIP_FUSED_HC (inside
    // enqueue_expand_mix_collapse_rms): 0-ULP identical to enqueue_expand + hc_mix_collapse_norm (with optional
    // ops/a8 NormStore emit). Graph-capture safe.
    template <hcs::Spec ExpandS, hcs::Spec NextS, class MPrev, class MNext>
    void hc_expand_mix_collapse_norm(const float* sub, const float* residual, const MPrev* prev_mixes,
                                     const float* next_fn, const float* next_base, const float* next_scale,
                                     const float* gain, unsigned rows, float* stream_out, MNext* next_mixes,
                                     float* part_buf, float* tmp_u, float* out, const char* tag,
                                     A8Slot* emit = nullptr) {
        a8_drop(out);
        const bool emit_a8 =
            emit != nullptr && pf_a8_producer && c.hidden % 32U == 0U && c.hidden <= emit->a8.pitch && rows <= rmax;
        if (fused_hc && c.hidden == NextS.hidden) {
            if (emit_a8) {
                const strix::ops::a8::NormStore st{emit->a8, NextS.hidden};
                check(hcc::enqueue_expand_mix_collapse_rms<ExpandS, NextS, NextS.store, NormTraits, NextS.hidden>(
                          hcc::SubSum{sub, nullptr, nullptr}, residual, prev_mixes, next_fn, next_base, next_scale,
                          rows, 1U, c.hc_eps, c.rms_eps, gain, c.rms_eps, stream_out, part_buf, next_mixes, out, s, st),
                      tag);
                emit->x = out;
                emit->rows = rows;
                emit->width = c.hidden;
                return;
            }
            check(hcc::enqueue_expand_mix_collapse_rms<ExpandS, NextS, NextS.store, NormTraits, NextS.hidden>(
                      hcc::SubSum{sub, nullptr, nullptr}, residual, prev_mixes, next_fn, next_base, next_scale, rows,
                      1U, c.hc_eps, c.rms_eps, gain, c.rms_eps, stream_out, part_buf, next_mixes, out, s),
                  tag);
            return;
        }
        check(hcc::enqueue_expand<ExpandS>(hcc::SubSum{sub, nullptr, nullptr}, residual, prev_mixes, rows, c.hidden,
                                           stream_out, s),
              tag);
        hc_mix_collapse_norm<NextS>(stream_out, next_fn, next_base, next_scale, gain, rows, next_mixes, part_buf, tmp_u,
                                    out, tag, emit);
    }

    // Post-FFN HC boundary for step (R=1): expands f + x1 (post-attn stream) -> x0, fusing with either next layer's
    // hc_attn (when l+1 < last and not an Engram layer) or the output head (when l+1 == last == c.layers).
    void hc_step_ffn_out(std::uint32_t l) {
        if (l + 1U < last && !is_engram_layer(l + 1U)) {
            hc_expand_mix_collapse_norm<kSub, kSub>(f, x1, mix, t(blk(l + 1U, "hc_attn_fn.weight")).f(),
                                                    t(blk(l + 1U, "hc_attn_base.weight")).f(),
                                                    t(blk(l + 1U, "hc_attn_scale.weight")).f(),
                                                    t(blk(l + 1U, "attn_norm.weight")).f(), 1U, x0, mix, partial, u, xn,
                                                    "hc expand+next_attn");
            return;
        }
        if (l + 1U == last && last == c.layers) {
            hc_expand_mix_collapse_norm<kSub, kHead>(f, x1, mix, t("output_hc_fn.weight").f(),
                                                     t("output_hc_base.weight").f(),
                                                     t("output_hc_scale.weight").f(), t("output_norm.weight").f(), 1U,
                                                     x0, mixh, partial, u, xn, "hc expand+head");
            return;
        }
        check(hcc::enqueue_expand<kSub>(hcc::SubSum{f, nullptr, nullptr}, x1, mix, 1U, c.hidden, x0, s), "hc expand");
    }

    // ---- batched prompt: the same stages over a window of R rows (row r = position p0 + r) -----------------------
    // emit (pf_a8_producer): the norm's store also writes the A8 rows of y into the slot (ops/a8 NormStore: the quantiser's
    // group on the same FP32 y), and the slot is registered for y; without it, any slot over y is dropped.
    void norm_rows(const float* x, const float* weight, unsigned n, unsigned R, float* y, A8Slot* emit = nullptr) {
        namespace nm = strix::ops::norm;
        a8_drop(y);
        if (emit != nullptr && pf_a8_producer && n % 32U == 0U && n <= emit->a8.pitch && R <= rmax) {
            const strix::ops::a8::NormStore st{emit->a8, n};
            // rmsnorm_fused_kernel writes x only for Residual (false here): x is read-only
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(nm::rmsnorm_fused_kernel<NormTraits, 256, false, strix::ops::a8::NormStore>), dim3(R), dim3(256),
                               0, s, const_cast<float*>(x), nullptr, weight, 0, n, c.rms_eps, y, st);
            check(hipGetLastError(), "rmsnorm A8 rows launch");
            emit->x = y;
            emit->rows = R;
            emit->width = n;
            return;
        }
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(nm::rmsnorm_kernel<NormTraits, 256>), dim3(R), dim3(256), 0, s, x, weight, 0, n, c.rms_eps, y);
        check(hipGetLastError(), "rmsnorm rows launch");
    }
    // The norm of the first n values of R rows at row stride `stride`, in place (the kv latent of the 576-wide rows).
    void norm_rows_strided(float* x, std::uint32_t stride, const float* weight, unsigned n, unsigned R) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(strix::ops::norm::rmsnorm_strided_kernel<NormTraits, 256>), dim3(R), dim3(256), 0, s, x,
                           std::size_t{stride}, weight, 0, n, c.rms_eps, x, std::size_t{stride});
        check(hipGetLastError(), "rmsnorm strided rows launch");
    }
    void a8_drop(const float* y) noexcept {
        for (A8Slot* a : {&a8_xn, &a8_qa, &a8_pre})
            if (y != nullptr && a->x == y) a->x = nullptr;
    }
    // The A8 rows of x [R][x_stride] when x is a whole-row range of a live slot of width x_stride (else a8.codes == nullptr).
    strix::ops::a8::Rows a8_of(const float* x, std::uint32_t R, std::uint32_t x_stride) const noexcept {
        for (const A8Slot* a : {&a8_xn, &a8_qa, &a8_pre}) {
            if (a->x == nullptr || x < a->x || a->width != x_stride) continue;
            const std::size_t off = static_cast<std::size_t>(x - a->x);
            if (off % x_stride != 0U || off / x_stride + R > a->rows) continue;
            const std::size_t r0 = off / x_stride, groups = a->a8.pitch / 32U;
            return {a->a8.codes + r0 * a->a8.pitch, a->a8.deltas + r0 * groups, a->a8.sums + r0 * groups, a->a8.pitch};
        }
        return {};
    }
    // One A8 rows GEMM (shared core::f16_dense_tall::q8a8) over activation rows x [R][x_stride]; `batch` > 1 runs one product
    // per head (grid z) at x + z * batch_in, weights + z * batch_weight_bytes, y + z * batch_out.
    void q8a8_rows(const std::uint8_t* weights, std::uint32_t width, std::uint32_t outputs, std::uint32_t R, const float* x,
                   std::uint32_t x_stride, float* y, std::uint32_t y_stride, std::uint32_t batch = 1U, std::uint32_t batch_in = 0U,
                   std::uint32_t batch_out = 0U, bool round = false, const float* bias = nullptr, std::uint16_t* image = nullptr,
                   bool image_check_finite = true) {
        // A8 rows at the shared operand pitch: a pitch that is a multiple of 8 KiB (K_b 16384, V_b 32768, o_proj 16384)
        // aliases the 128 rows a CTA stage reads (strix/a8_row_pitch.hpp); same values, same bits.
        // pf_a8_producer: rows whose producer already stored their A8 rows (a8_of) skip the quantiser; same codes, same bits.
        auto pre = a8_of(x, R, x_stride);
        if (!pre.codes) {
            pre = {pr.codes, pr.deltas, pr.sums, strix::a8_row_pitch(x_stride)};
            strix::ds41::enqueue_quantize_a8(x, x_stride, R, pre.pitch, pre.codes, pre.deltas, pre.sums, s);
        }
        a8_drop(y);
        q8a8_packed(weights, width, outputs, R, pre, y, y_stride, batch, batch_in, batch_out, round, bias, image, image_check_finite);
    }
    void q8a8_packed(const std::uint8_t* weights, std::uint32_t width, std::uint32_t outputs, std::uint32_t R,
                     const strix::ops::a8::Rows& pre, float* y, std::uint32_t y_stride, std::uint32_t batch,
                     std::uint32_t batch_in, std::uint32_t batch_out, bool round, const float* bias, std::uint16_t* image,
                     bool image_check_finite = true) {
        namespace q8 = strix::core::f16_dense_tall::q8a8;
        q8::View v{};
        v.weight = weights;
        v.codes = pre.codes;
        v.deltas = pre.deltas;
        v.out = y != nullptr ? y : reinterpret_cast<float*>(image);  // the image form never writes out (supported() wants one)
        v.row_bytes = static_cast<std::uint32_t>(row_bytes(8U, width));
        v.in = width;
        v.count = outputs;
        v.rows = R;
        v.x_stride = pre.pitch;
        v.out_stride = y_stride;
        v.batch = batch;
        v.batch_in = batch_in;
        v.batch_out = batch_out;
        v.batch_weight_bytes = std::uint64_t{outputs} * v.row_bytes;
        v.round_bf16 = round ? 1U : 0U;  // the Linear's bf16 epilogue (+ bias) in the GEMM's store: y = R(sum + bias)
        v.bias = round ? bias : nullptr;
        if (image != nullptr) {  // the bf16 cache-row image of the outputs (y unused): store_rows' bits and flag rule
            if (!q8::supported_image(v, image)) throw std::runtime_error("hy4 hip forward: A8 rows image GEMM refuses width " + std::to_string(width));
            if (image_check_finite) q8::enqueue_image<strix::attn_core::cache_rows::ImageEpilogue>(v, image, flag, s);
            else q8::enqueue_bf16(v, image, s);
            check(hipGetLastError(), "q8a8 rows image launch");
            return;
        }
        if (!q8::supported(v)) throw std::runtime_error("hy4 hip forward: A8 rows GEMM refuses width " + std::to_string(width));
        q8::enqueue(v, s);
        check(hipGetLastError(), "q8a8 rows launch");
    }
    // y[r] = W x[r] (+ bias): Q8_0 on the A8 rows GEMM, other types on the dense rows launcher; BF16 output when round.
    void linear_rows(const std::string& name, const float* x, std::uint32_t width, std::uint32_t outputs, std::uint32_t R, float* y,
                     bool round = true, const float* bias = nullptr) {
        a8_drop(y);
        if (rot_linear_rows(name, x, width, outputs, R, y, round, bias)) return;
        const auto& tw = t(name);
        if (tw.dims.at(0) != width || tw.bytes != row_bytes(tw.type, width) * outputs)
            throw std::runtime_error("hy4 hip forward: shape of " + name);
        if (tw.type == 8U) {
            if (window_q8_f16 && round && strix::core::prompt_projection::try_q8_f16(
                    {tw.p, x, y, width, outputs, R, width, outputs, bias, true}, s))
                return;
            // pf_store_epilogue: the epilogue below runs in the GEMM's store instead (same function, same FP32 sum: same bits)
            const bool fused = round && pf_store_epilogue;
            q8a8_rows(tw.p, width, outputs, R, x, width, y, outputs, 1U, 0U, 0U, fused, bias);
            if (fused) {
                check(hipGetLastError(), "linear rows epilogue launch");
                return;
            }
        } else {
            HipDenseRowsView v;
            v.x = x;
            v.input = HipActivationStorage::fp32;
            v.weights = tw.p;
            v.ggml_type = tw.type;
            v.width = width;
            v.outputs = outputs;
            v.rows = R;
            v.out = y;
            launch_hip_dense_rows(v, s);
        }
        if (round) glu::launch_epilogue<glu::Round::bf16>(y, bias, outputs, std::size_t{R} * outputs, y, s);
        check(hipGetLastError(), "linear rows epilogue launch");
    }
    // y[r] = W op(r) with op an elementwise pre-op of FP32 rows (ops/a8 SigmoidGate / Swiglu: the shared glu functions) whose
    // result rows would be x [R][width]. pf_a8_producer + Q8_0 W: one quantiser pass stores the A8 rows of op (x is never
    // written; the slot stands for it during this Linear). Else: separate() writes x, then the plain linear_rows.
    template <class Pre, class Separate>
    void linear_rows_pre(const std::string& name, const Pre& op, Separate&& separate, float* x, std::uint32_t width, std::uint32_t outputs,
                         std::uint32_t R, float* y) {
        const std::uint32_t pitch = strix::a8_row_pitch(width);
        if (rot_dense.count(name) != 0U) {
            separate();
            linear_rows(name, x, width, outputs, R, y);
            return;
        }
        const auto& weight = t(name);
        if (window_q8_f16 && weight.type == 8U && strix::core::prompt_projection::supports_q8_f16(
                {weight.p, x, y, width, outputs, R, width, outputs})) {
            separate();
            linear_rows(name, x, width, outputs, R, y);
            return;
        }
        if (!pf_a8_producer || weight.type != 8U || width % 32U != 0U || R > rmax) {
            separate();
            linear_rows(name, x, width, outputs, R, y);
            return;
        }
        a8_pre.a8 = strix::ops::a8::Rows{pr.codes, pr.deltas, pr.sums, pitch};  // pr.codes holds R x (wide + pad) >= R x pitch
        strix::ops::a8::launch_quantize_rows(op, width, R, a8_pre.a8, s);
        check(hipGetLastError(), "pre-op A8 rows launch");
        a8_pre.x = x;
        a8_pre.rows = R;
        a8_pre.width = width;
        linear_rows(name, x, width, outputs, R, y);
        a8_pre.x = nullptr;
    }

    struct MultiSpec {
        std::string name;
        std::uint32_t outputs;
        float* out;
    };
    // Zero-copy sibling Q8_0 projection concatenation (0-ULP identical to separate linear_rows calls).
    bool linear_rows_multi(std::span<const MultiSpec> specs, const float* x, std::uint32_t width, std::uint32_t R) {
        namespace q8 = strix::core::f16_dense_tall::q8a8;
        if (pf_concat <= 0 || !pf_store_epilogue || window_q8_f16 || R <= 16U || width % 128U != 0U ||
            specs.size() < 2U || specs.size() > q8::MultiView::kMaxSegments)
            return false;
        const std::size_t rb = row_bytes(8U, width);
        q8::MultiView mv{};
        mv.seg_count = static_cast<std::uint32_t>(specs.size());
        mv.row_bytes = static_cast<std::uint32_t>(rb);
        mv.in = width;
        mv.rows = R;
        mv.round_bf16 = 1U;
        std::uint32_t col = 0U;
        for (std::size_t i = 0; i < specs.size(); ++i) {
            const auto& sp = specs[i];
            if (rot_dense.count(sp.name) != 0U || sp.outputs == 0U || sp.outputs % 16U != 0U) return false;
            const auto& tw = t(sp.name);
            if (tw.type != 8U || tw.dims.at(0) != width || tw.bytes != rb * sp.outputs) return false;
            col += sp.outputs;
            if (i == 0U) { mv.w0 = tw.p; mv.out0 = sp.out; mv.stride0 = sp.outputs; if (specs.size() > 1U) mv.end0 = col; }
            else if (i == 1U) { mv.w1 = tw.p; mv.out1 = sp.out; mv.stride1 = sp.outputs; if (specs.size() > 2U) mv.end1 = col; }
            else if (i == 2U) { mv.w2 = tw.p; mv.out2 = sp.out; mv.stride2 = sp.outputs; if (specs.size() > 3U) mv.end2 = col; }
            else { mv.w3 = tw.p; mv.out3 = sp.out; mv.stride3 = sp.outputs; }
        }
        mv.count = col;
        auto pre = a8_of(x, R, width);
        if (!pre.codes) {
            pre = {pr.codes, pr.deltas, pr.sums, strix::a8_row_pitch(width)};
            strix::ds41::enqueue_quantize_a8(x, width, R, pre.pitch, pre.codes, pre.deltas, pre.sums, s);
        }
        mv.codes = pre.codes;
        mv.deltas = pre.deltas;
        mv.x_stride = pre.pitch;
        if (!q8::supported_multi(mv)) return false;
        for (const auto& sp : specs) a8_drop(sp.out);
        q8::enqueue_multi(mv, s);
        check(hipGetLastError(), "q8a8 multi rows launch");
        return true;
    }

    // Fused gate + up + SwiGLU(bf16) + A8 StoreA8<true, true> -> down projection (0-ULP identical to separate
    // gate, up, and Swiglu pre-op A8 + down; skips all FP32 pr.g/pr.up/pr.act DRAM writes and reads).
    bool linear_rows_glu_down(const std::string& gate_name, const std::string& up_name, const std::string& down_name,
                              const float* x, std::uint32_t width, std::uint32_t ff, std::uint32_t R, float* y) {
        namespace q8 = strix::core::f16_dense_tall::q8a8;
        if (!pf_glu_a8 || !pf_a8_producer || !pf_store_epilogue || window_q8_f16 || R <= 16U || R > rmax ||
            width % 128U != 0U || ff == 0U || ff % 32U != 0U)
            return false;
        if (rot_dense.count(gate_name) != 0U || rot_dense.count(up_name) != 0U || rot_dense.count(down_name) != 0U)
            return false;
        const auto& wg = t(gate_name);
        const auto& wu = t(up_name);
        const auto& wd = t(down_name);
        const std::size_t rb = row_bytes(8U, width);
        if (wg.type != 8U || wu.type != 8U || wd.type != 8U ||
            wg.dims.at(0) != width || wg.bytes != rb * ff ||
            wu.dims.at(0) != width || wu.bytes != rb * ff)
            return false;
        const auto pre = a8_of(x, R, width);
        if (!pre.codes || pre.codes == pr.codes) return false;  // input A8 must not alias pr.codes output
        const std::uint32_t pitch = strix::a8_row_pitch(ff);
        q8::View v{};
        v.weight = wg.p;
        v.codes = pre.codes;
        v.deltas = pre.deltas;
        v.out = pr.act;  // never written by StoreA8<true> (supported() requires non-null)
        v.row_bytes = static_cast<std::uint32_t>(rb);
        v.in = width;
        v.count = ff;
        v.rows = R;
        v.x_stride = pre.pitch;
        v.out_stride = ff;
        if (!q8::supported_a8(v)) return false;
        a8_drop(pr.g);
        a8_drop(pr.up);
        a8_drop(pr.act);
        const q8::A8Output dst{pr.codes, pr.deltas, pr.sums, pitch};
        q8::enqueue_a8<true, true>(v, dst, wu.p, glu::no_clamp, s);
        check(hipGetLastError(), "q8a8 glu a8 launch");
        a8_pre.a8 = strix::ops::a8::Rows{pr.codes, pr.deltas, pr.sums, pitch};
        a8_pre.x = pr.act;
        a8_pre.rows = R;
        a8_pre.width = ff;
        linear_rows(down_name, pr.act, ff, width, R, y);
        a8_pre.x = nullptr;
        return true;
    }

    // Engram row requests of window [p0, p0 + R) for one Engram ordinal; tok(q) is the token at position q.
    template <class Tok> std::vector<strix::engram::RowRequest> engram_window_requests(std::uint32_t ordinal, std::uint32_t p0, std::uint32_t R,
                                                                                    Tok&& tok) const {
        const std::uint32_t heads = c.engram_heads();
        std::vector<strix::engram::RowRequest> req;
        req.reserve(std::size_t{R} * heads);
        if (engram_hash->columns() != heads) throw std::runtime_error("hy4 hip forward: Engram rows per position");
        std::vector<std::uint64_t> rows(heads);
        // The shared hash reads only the n-gram ending at q: hand it that tail of the sequence (tokens q - n + 1 .. q in
        // order, shorter at the sequence start) so a window whose ids are not all in `tokens` yet hashes the same rows.
        std::vector<std::uint32_t> tail(c.ngram);
        for (std::uint32_t r = 0; r < R; ++r) {
            const auto q = p0 + r;
            const std::uint32_t n = std::min<std::uint32_t>(q, c.ngram - 1U) + 1U;
            for (std::uint32_t k = 0; k < n; ++k) {
                const std::uint32_t pos_k = q + 1U - n + k;
                tail[k] = engram_token_at(pos_k, tok(pos_k));
            }
            fill_engram_requests(std::span<const std::uint32_t>(tail.data(), n), n - 1U, ordinal, rows, req);
        }
        return req;
    }

    // Read-ahead of a prompt window's Engram rows (the ids are known before the layers run): one block per Engram layer
    // of this stage, in layer order, on the shared engram::ReadAhead worker. The bytes are RowReader::read's for the
    // same requests (the incumbent synchronous read at the layer), so no bit changes; the read overlaps the GPU's
    // layers instead of running after the MoE status sync of the layer before. A window already queued is kept.
    template <class Tok> void engram_submit(std::uint32_t p0, std::uint32_t R, Tok&& tok) {
        ensure_engram_reader();
        if (!engram_reader || engram_windows.count(p0) != 0U) return;
        if (!engram_ahead) engram_ahead = std::make_unique<strix::engram::ReadAhead>(*engram_reader);
        auto it = engram_windows.try_emplace(p0, R, *engram_ahead, c.engram_layers, first, last, engram_stagger).first;
        auto& reads = it->second.reads;
        if (!reads.pending()) {
            engram_windows.erase(it);
            return;
        }
        const auto requests = [&](std::size_t ord) {
            return engram_window_requests(static_cast<std::uint32_t>(ord), p0, R, tok);
        };
        try {
            do { reads.submit_next(requests); } while (!engram_stagger && reads.pending());
        } catch (...) {
            engram_windows.erase(it);
            throw;
        }
    }

    // The uploads have consumed the window's buffers by the time it is erased.
    void engram_release_all() noexcept {
        cancel_bonus_engram();
        engram_windows.clear();
    }

    void engram_rows_stage(std::uint32_t l, std::uint32_t ordinal, std::uint32_t p0, std::uint32_t R, bool any_off) {
        const std::uint32_t heads = c.engram_heads();
        const auto win = engram_windows.find(p0);
        if (win == engram_windows.end() || win->second.rows != R)
            throw std::logic_error("hy4 hip forward: Engram rows of the window were not queued");
        const auto host = win->second.reads.wait(ordinal);
        const std::size_t row_count = std::size_t{R} * heads;
        if (host.size() != row_count * engram_raw_row_bytes()) throw std::logic_error("hy4 hip forward: Engram read-ahead block size");
        // the block stays allocated until this window is erased after stream synchronization
        check(hipMemcpyAsync(pr.erows, host.data(), host.size(), hipMemcpyHostToDevice, s), "engram rows upload");
        strix::engram::RowPrepView pv;
        pv.form = strix::engram::RowPrepForm::head_rms_bf16;
        pv.fmt = engram_row_format;
        pv.rows = pr.erows;
        pv.row_count = row_count;
        pv.out = pr.e;
        pv.norm_weight = t(blk(l, "engram_lookup_norm.weight")).f();
        pv.heads = heads;
        pv.eps = c.engram_norm_eps;
        enqueue_engram_head_rms(pv);
        const auto width = heads * c.engram_dim;
        linear_rows(blk(l, "engram_kv.weight"), pr.e, width, 5U * c.hidden, R, pr.kvout, true, t(blk(l, "engram_kv_b.weight")).f());
        strix::engram::InjectView iv;
        iv.form = strix::engram::InjectForm::normalized_bf16;
        iv.stream = pr.x0;
        iv.kv = pr.kvout;
        iv.w0 = t(blk(l, "engram_gate.weight")).f();
        iv.w1 = engram_w1.at(l);
        iv.gate_off = any_off ? pr.gate_off : nullptr;
        iv.rows = R;
        iv.hidden = c.hidden;
        iv.copies = 4;
        iv.eps = c.engram_norm_eps;
        strix::engram::hip::enqueue_inject<strix::engram::InjectForm::normalized_bf16>(iv, s);
        check(hipGetLastError(), "engram rows launch");
    }

    // Token keys of the window -> ring; the R / 4 groups the window closes (p0 % 8 == 0) pooled, rotated, stored.
    void index_keys_rows(std::uint32_t l, std::uint32_t p0, std::uint32_t R, bool ik_ready = false) {
        namespace dcr = strix::attn_core::cache_rows;
        namespace rp = strix::ops::rope;
        if (!ik_ready) linear_rows(blk(l, "indexer.attn_k.weight"), pr.xn, c.hidden, kIdxDim, R, pr.ik);
        norm_rows(pr.ik, t(blk(l, "indexer.k_norm.weight")).f(), kIdxDim, R, pr.ik);
        check(dcr::store_rows({pr.ik, kIdxDim, iota + p0, 0U, R, tk_rows[l], tkeys[l], flag}, s), "token key rows store");
        const std::uint32_t g0 = p0 / kIdxRatio, ng = R / kIdxRatio;
        constexpr std::uint64_t q8_square = std::uint64_t{kIdxDim} * (kIdxDim / 32U) * 34U;
        const auto& ape = tensor_of(l, "indexer_compressor_ape.weight", 0U, std::uint64_t{kIdxRatio} * kIdxDim * 4U);
        const auto& nw = tensor_of(l, "indexer_compressor_norm.weight", 0U, std::uint64_t{kIdxDim} * 4U);
        if (ng != 0U && t(blk(l, "indexer_compressor_value.weight")).type == kTypeBf16) {  // the next-token block's (index_group)
            constexpr std::uint64_t bf16_square = std::uint64_t{kIdxDim} * kIdxDim * 2U;
            const auto& wv = tensor_of(l, "indexer_compressor_value.weight", kTypeBf16, bf16_square);
            const auto& wg = tensor_of(l, "indexer_compressor_gate.weight", kTypeBf16, bf16_square);
            const PoolViewOf<Bf16Ape> v{tkeys[l], tk_rows[l].ring, iota + g0,
                                        Bf16Ape{reinterpret_cast<const std::uint16_t*>(wv.p), reinterpret_cast<const std::uint16_t*>(wg.p),
                                                ape.f(), nw.f(), c.rms_eps},
                                        pr.pooled};
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(strix::attn_core::group_pool::pool_groups_kernel<PoolViewOf<Bf16Ape>>), dim3(ng),
                                 dim3(kIdxDim), 0, s, v);
        } else if (ng != 0U) {
            const auto& wv = tensor_of(l, "indexer_compressor_value.weight", strix::hip_ggml::type_q8_0, q8_square);
            const auto& wg = tensor_of(l, "indexer_compressor_gate.weight", strix::hip_ggml::type_q8_0, q8_square);
            const PoolView v{tkeys[l], tk_rows[l].ring, iota + g0, Q8Ape{wv.p, wg.p, ape.f(), nw.f(), c.rms_eps}, pr.pooled};
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(strix::attn_core::group_pool::pool_groups_kernel<PoolView>), dim3(ng), dim3(kIdxDim), 0, s, v);
        }
        if (ng == 0U) return;
        check(hipGetLastError(), "group pool rows launch");
        const auto [cs_idx, sn_idx] = rope_tables_for_slot(bound, true, g0 * kIdxRatio, (g0 + ng - 1U) * kIdxRatio + 1U);
        rp::launch<rp::Round::bf16>({pr.pooled, ng, 1U, kIdxDim, kIdxDim, kIdxDim / 2U, kIdxDim / 4U, cs_idx, sn_idx, pr.iota4 + g0, false}, s);
        check(dcr::store_rows({pr.pooled, kIdxDim, iota + g0, 0U, ng, {kIdxDim, 0U}, gkeys[l], flag}, s), "group key rows store");
    }

    // Rows [a, a + n) of the window (positions p .. p + n - 1, all past the dense range): query, head weights, score scan
    // of each row's visible groups, G6 select -> pr.ilist [n][stride] / pr.list_n [n].
    void index_select_rows(std::uint32_t l, std::uint32_t p, std::uint32_t n, std::uint32_t a) {
        namespace rp = strix::ops::rope;
        linear_rows(blk(l, "indexer.attn_q_b.weight"), pr.qa + std::size_t{a} * c.q_lora, c.q_lora, kIdxHeads * kIdxDim, n, pr.iq);
        const auto [cs_idx, sn_idx] = rope_tables_for_slot(bound, true, p, p + n);
        rp::launch<rp::Round::bf16>({pr.iq, n, kIdxHeads, kIdxHeads * kIdxDim, kIdxDim, kIdxDim / 2U, kIdxDim / 4U, cs_idx, sn_idx, iota + p, false},
                                    s);
        linear_rows(blk(l, "indexer.proj.weight"), pr.xn + std::size_t{a} * c.hidden, c.hidden, kIdxHeads, n, pr.hwraw, false);
        // Stream order makes score scratch reusable once the preceding tile has emitted its lists.
        for (unsigned offset = 0; offset < n;) {
            const unsigned rows = skeys_tile ? std::min(skeys_tile, n - offset) : n;
            index_score_tile(l, p + offset, rows, offset);
            offset += rows;
        }
    }

    void index_score_tile(unsigned l, unsigned p, unsigned n, unsigned offset) {
        namespace gs = strix::attn_core::group_scan;
        const auto* query = pr.iq + std::size_t{offset} * kIdxHeads * kIdxDim;
        const auto* weights = pr.hwraw + std::size_t{offset} * kIdxHeads;
        auto* counts = pr.list_n + offset;
        const unsigned P = gi::visible_groups(preset::indexer, p + n - 1U);
        bool scored = false;
        if (pf_index_wmma) {
            // Only this tile's counts are dead until selection.
            check(hipMemsetAsync(counts, 0, sizeof(std::uint32_t), s), "group key bound clear");
            scored = gs::try_group_wmma<ScanView>({ScanRows{gkeys[l], iota + p}, query, weights, pr.skeys,
                                                   pr.hist0, counts, n, group_cap, P},
                                                  gi::pick_count(preset::indexer), s);
        }
        if (!scored) {
            check(hipMemsetAsync(pr.hist0, 0, std::size_t{n} * 256U * sizeof(std::uint32_t), s), "score histogram rows clear");
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gs::score_kernel<ScanView>), dim3((P + gs::kThreads - 1U) / gs::kThreads, n), dim3(gs::kThreads), 0, s,
                               ScanRows{gkeys[l], iota + p}, query, weights, pr.skeys, group_cap, pr.hist0);
        }
        check(hipGetLastError(), "group score rows launch");
        namespace sel = strix::attn_core::group_select;
        auto* lists = pr.ilist + std::size_t{offset} * kIndexListStride;
        if (select_radix3 && P > gi::pick_count(preset::indexer)) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(sel::radix3_kernel<SelectView>), dim3(n), dim3(1024), 0, s,
                                sel::PositionRows{iota + p}, pr.skeys, group_cap, lists, counts);
        } else {
            sel::enqueue_select<SelectView>(sel::PositionRows{iota + p}, n, pr.skeys, group_cap, pr.hist0, lists, counts, s);
        }
        check(hipGetLastError(), "group select rows launch");
    }

    // Expanded MHA (FAST). The norm already rounded each latent to BF16. Widening the committed
    // ring restores its FP32 bits even after an owner change, prefix restore or scalar lead.
    // The current rows' store and both consumers of this one A8 pack share the same stream.
    void attention_mha_rows(std::uint32_t l, std::uint32_t p0, std::uint32_t R, std::uint16_t* lat_buf,
                            strix::attn::cache_rows::Rows lat_spec) {
        using MP = SwaMhaPolicy;
        const auto keys = cr::aligned_window<kMhaKeyTile>(strix::attn_core::mask::window_lo(p0, c.window), p0 + R);
        const cr::WindowPrefix<MP::kLat> input{lat_buf, lat_spec, keys};
        if (!input.valid()) throw std::logic_error("hy4 hip forward: expanded keys exceed the retained latent ring");
        const std::uint32_t kl = MP::kLat, H = MP::kHeads;
        const strix::ops::a8::Rows packed{pr.codes, pr.deltas, pr.sums, strix::a8_row_pitch(kl)};
        strix::ops::a8::launch_quantize_rows(input, kl, keys.rows(), packed, s);
        check(hipGetLastError(), "mha latent A8 pack");
        const auto expand = [&](const std::uint8_t* weight, unsigned width, std::uint16_t* image) {
            q8a8_packed(weight, kl, width, keys.rows(), packed, nullptr, width, 1U, 0U, 0U, false, nullptr, image);
        };
        expand(kb_t[l], H * MP::kNope, mha_k);
        expand(t(blk(l, "attn_v_b.weight")).p, H * MP::kDim, mha_v);
        const MP::Args a{pr.qv, mha_k, mha_v, lat_buf, t(blk(l, "attn_sinks.weight")).f(), pr.o, flag, R, p0,
                         c.window, lat_spec.ring - 1U, keys};
        strix::attn_core::dense::launch<MP>(a, H, s);
        check(hipGetLastError(), "mha flash rows launch");
    }
    void attention_rows(std::uint32_t l, std::uint32_t p0, std::uint32_t R) {  // pr.xn -> pr.f
        namespace dcr = strix::attn_core::cache_rows;
        namespace rp = strix::ops::rope;
        const std::uint32_t H = c.heads[l], qk = c.qk_head(), kl = c.kv_lora, rope = c.qk_rope, vd = c.v_head, row = kl + rope;
        const bool idx = c.indexed[l] != 0U;
        if (idx ? H != 32U : H != 64U) throw std::runtime_error("hy4 hip forward: head count outside the flash presets");
        if (c.qk_nope % 64U != 0U || qk % 32U != 0U) throw std::runtime_error("hy4 hip forward: q head geometry unsupported by K_b A8 GEMM");
        const std::uint32_t* pp = iota + p0;
        const auto gate_name = blk(l, "attn_gate.weight");
        const auto out_name = blk(l, "attn_output.weight");
        const auto& gw = t(gate_name);
        const auto& ow = t(out_name);
        const int concat_mode = (pf_concat == 0 || pf_concat == 1 || pf_concat == 2) ? pf_concat : 0;
        const bool use_gate_bf16 = pf_gate_bf16 && pr.gate_bf16 != nullptr && (concat_mode == 0 || concat_mode == 2) &&
                                   pf_store_epilogue && pf_a8_producer && !window_q8_f16 &&
                                   R <= rmax && (H * vd) % 32U == 0U &&
                                   rot_dense.count(gate_name) == 0U && rot_dense.count(out_name) == 0U &&
                                   gw.type == 8U && gw.dims.at(0) == c.hidden && gw.bytes == row_bytes(8U, c.hidden) * H * vd &&
                                   ow.type == 8U;
        const std::array<MultiSpec, 4> attn_specs = {{
            {gate_name, H * vd, pr.gate},
            {blk(l, "attn_q_a.weight"), c.q_lora, pr.qa},
            {blk(l, "attn_kv_a_mqa.weight"), row, pr.ckv},
            {blk(l, "indexer.attn_k.weight"), kIdxDim, pr.ik},
        }};
        bool attn_fused = false;
        if (concat_mode == 2) {
            if (use_gate_bf16) {
                q8a8_rows(gw.p, c.hidden, H * vd, R, pr.xn, c.hidden, nullptr, H * vd, 1U, 0U, 0U, false, nullptr, pr.gate_bf16, false);
            } else {
                linear_rows(gate_name, pr.xn, c.hidden, H * vd, R, pr.gate);
            }
            attn_fused = linear_rows_multi(std::span<const MultiSpec>(attn_specs.data() + 1U, idx ? 3U : 2U), pr.xn, c.hidden, R);
            if (!attn_fused) linear_rows(blk(l, "attn_q_a.weight"), pr.xn, c.hidden, c.q_lora, R, pr.qa);
        } else if (concat_mode == 1) {
            attn_fused = linear_rows_multi(std::span<const MultiSpec>(attn_specs.data(), idx ? 4U : 3U), pr.xn, c.hidden, R);
            if (!attn_fused) {
                linear_rows(gate_name, pr.xn, c.hidden, H * vd, R, pr.gate);
                linear_rows(blk(l, "attn_q_a.weight"), pr.xn, c.hidden, c.q_lora, R, pr.qa);
            }
        } else {
            if (use_gate_bf16) {
                q8a8_rows(gw.p, c.hidden, H * vd, R, pr.xn, c.hidden, nullptr, H * vd, 1U, 0U, 0U, false, nullptr, pr.gate_bf16, false);
            } else {
                linear_rows(gate_name, pr.xn, c.hidden, H * vd, R, pr.gate);
            }
            linear_rows(blk(l, "attn_q_a.weight"), pr.xn, c.hidden, c.q_lora, R, pr.qa);
        }
        norm_rows(pr.qa, t(blk(l, "attn_q_a_norm.weight")).f(), c.q_lora, R, pr.qa, &a8_qa);
        linear_rows(blk(l, "attn_q_b.weight"), pr.qa, c.q_lora, H * qk, R, pr.qv);
        const auto [cs, sn] = rope_tables_for_slot(bound, idx, p0, p0 + R);
        rp::launch<rp::Round::bf16>({pr.qv, R, H, H * qk, qk, c.qk_nope, rope / 2U, cs, sn, pp, false}, s);
        if (!attn_fused) linear_rows(blk(l, "attn_kv_a_mqa.weight"), pr.xn, c.hidden, row, R, pr.ckv);
        // the latent 512 of each 576-wide row normalised (the norm reads rows of n): gather, norm, scatter back
        if (pf_a8_producer) {
            norm_rows_strided(pr.ckv, row, t(blk(l, "attn_kv_a_norm.weight")).f(), kl, R);
        } else {
            check(hipMemcpy2DAsync(pr.ckn, kl * 4U, pr.ckv, row * 4U, kl * 4U, R, hipMemcpyDeviceToDevice, s), "latent gather");
            norm_rows(pr.ckn, t(blk(l, "attn_kv_a_norm.weight")).f(), kl, R, pr.ckn);
            check(hipMemcpy2DAsync(pr.ckv, row * 4U, pr.ckn, kl * 4U, kl * 4U, R, hipMemcpyDeviceToDevice, s), "latent scatter");
        }
        rp::launch<rp::Round::bf16>({pr.ckv, R, 1U, row, row, kl, rope / 2U, cs, sn, pp, false}, s);
        // Compact persistent SWA ring (1,024 rows) + shared temporary prompt ring (8,192 rows):
        // stage halo [halo_lo, p0) + R new rows into pr.swa_latent, attend, and persist trailing rows into latent[l].
        std::uint16_t* active_lat = latent[l];
        cr::Rows active_spec = latent_rows[l];
        if (!idx && pr.swa_latent != nullptr && latent_rows[l].ring < pr.swa_ring) {
            active_lat = pr.swa_latent;
            active_spec = {row, pr.swa_ring};
            const std::uint32_t win_lo = strix::attn_core::mask::window_lo(p0, c.window);
            const std::uint32_t halo_lo = pf_mha ? (win_lo & ~(kMhaKeyTile - 1U)) : win_lo;
            const std::uint32_t src_ring = latent_rows[l].ring;
            for (std::uint32_t q = halo_lo; q < p0;) {
                const std::uint32_t s_off = q & (src_ring - 1U);
                const std::uint32_t d_off = q & (pr.swa_ring - 1U);
                const std::uint32_t chunk = std::min({p0 - q, src_ring - s_off, pr.swa_ring - d_off});
                check(hipMemcpyAsync(pr.swa_latent + std::size_t{d_off} * row, latent[l] + std::size_t{s_off} * row,
                                     std::size_t{chunk} * row * sizeof(std::uint16_t), hipMemcpyDeviceToDevice, s),
                      "swa halo stage");
                q += chunk;
            }
            check(dcr::store_rows({pr.ckv, row, pp, 0U, R, active_spec, active_lat, flag}, s), "latent prompt ring store");
            const std::uint32_t tail = std::min(R, src_ring);
            const std::uint32_t tail_off = R - tail;
            check(dcr::store_rows({pr.ckv + std::size_t{tail_off} * row, row, pp + tail_off, 0U, tail, latent_rows[l], latent[l], flag}, s),
                  "latent compact ring commit");
        } else {
            check(dcr::store_rows({pr.ckv, row, pp, 0U, R, latent_rows[l], latent[l], flag}, s), "latent rows store");
        }
        if (idx) index_keys_rows(l, p0, R, attn_fused);
        if (ring_io.record_kv_ready) {
            check(hipEventRecord(ring_io.kv_ready[l], s), "ring kv ready record");
            ring_io.last_kv_layer = l;
        }
        const std::size_t n = std::size_t{R} * H * vd;
        bool v_b_fused_a8 = false;
        if (pf_mha && !idx) {  // expanded-MHA form (FAST lever): pr.qv + the latent rows -> pr.o FP32
            attention_mha_rows(l, p0, R, active_lat, active_spec);
        } else {
            // absorbed query per head: native 192-wide attn_k_b (no kb_pad copy) x q_nope of each head row, batched over heads
            const auto& kb = t(blk(l, "attn_k_b.weight"));
            if (q_image) {
                // pf_store_epilogue: the GEMM stores encode(sum) into pr.qt's first kl columns with the writer's flag rule
                // (dcr::ImageEpilogue) and the roped tail (already bf16 values in qv) goes through the same writer as rope-wide
                // rows at positions subrow(k): every element of pr.qt once, the bits of the FP32 qfull + store_rows path.
                q8a8_rows(kb.p, c.qk_nope, kl, R, pr.qv, H * qk, nullptr, H * row, H, qk, row, false, nullptr, pr.qt);
                check(dcr::store_rows({pr.qv + c.qk_nope, qk, pr.qtail, 0U, R * H, {rope, 0U}, pr.qt, flag}, s), "query tail rows image");
            } else {
                q8a8_rows(kb.p, c.qk_nope, kl, R, pr.qv, H * qk, pr.qfull, H * row, H, qk, row);
                check(hipMemcpy2DAsync(pr.qfull + kl, row * 4U, pr.qv + c.qk_nope, qk * 4U, rope * 4U, std::size_t{R} * H, hipMemcpyDeviceToDevice, s),
                      "q rope rows copy");
                check(dcr::store_rows({pr.qfull, row, nullptr, 0U, R * H, {row, 0U}, pr.qt, flag}, s), "query operand rows image");
            }
            const float* sinks = t(blk(l, "attn_sinks.weight")).f();
            if (idx) {
                const std::uint32_t nd = index_dense_rows(p0, R);
                if (nd) {  // causal prefix: list = iota (stride 0), length t + 1 = iota[p0 + 1 + r]
                    DsaPolicy::Args a{latent[l], iota, iota + p0 + 1U, 0U, 0U, 0U, 0U, pr.qt, sinks, pr.olat};
                    strix::attn_core::sparse::launch_flash_rows<DsaPolicy, 32U>(a, nd * DsaSpec::kGroups, s, p0 + nd);
                }
                if (nd < R) {
                    index_select_rows(l, p0 + nd, R - nd, nd);
                    if (nx.sink || df.on) dfly_capture_prompt_tail(l, p0 + R - 1U, R - nd - 1U);
                    DsaPolicy::Args a{latent[l], pr.ilist, pr.list_n, kIndexListStride, 0U, 0U, 0U, pr.qt + std::size_t{nd} * H * row, sinks,
                                      pr.olat + std::size_t{nd} * H * kl};
                    strix::attn_core::sparse::launch_flash_rows<DsaPolicy, 32U>(a, (R - nd) * DsaSpec::kGroups, s, kIndexListStride);
                }
            } else {
                SwaPolicy::Args a{active_lat, nullptr, nullptr, 0U, p0, c.window, active_spec.ring - 1U, pr.qt, sinks, pr.olat};
                strix::attn_core::sparse::launch_flash_rows<SwaPolicy, 32U>(a, R * SwaSpec::kGroups, s, std::min(p0 + R, c.window));
            }
            check(hipGetLastError(), "flash rows launch");
            const auto& vb = t(blk(l, "attn_v_b.weight"));
            if (vb.type != 8U || vb.bytes != row_bytes(8U, kl) * vd * H) throw std::runtime_error("hy4 hip forward: attn_v_b is not Q8_0");
            // Fused attn_v_b + SigmoidGate(bf16) + A8 quantize (0-ULP): skips FP32 pr.o roundtrip and SigmoidGate launch.
            // Input pr.olat A8 lives in pr.codes/deltas/sums; fused output A8 is carved from dead pr.o (zero extra UMA).
            if (use_gate_bf16 && R > 16U) {
                namespace q8 = strix::core::f16_dense_tall::q8a8;
                const std::uint32_t out_pitch = strix::a8_row_pitch(H * vd);
                const std::size_t o_codes_bytes = (std::size_t{R} * out_pitch + 255U) & ~std::size_t{255U};
                const std::size_t o_meta_bytes = (std::size_t{R} * (out_pitch / 32U) * sizeof(float) + 255U) & ~std::size_t{255U};
                const std::uint32_t in_pitch = strix::a8_row_pitch(H * kl);
                q8::View v{};
                v.weight = vb.p;
                v.codes = pr.codes;
                v.deltas = pr.deltas;
                v.out = pr.o;
                v.row_bytes = static_cast<std::uint32_t>(row_bytes(8U, kl));
                v.in = kl;
                v.count = vd;
                v.rows = R;
                v.x_stride = in_pitch;
                v.out_stride = H * vd;
                v.batch = H;
                v.batch_in = kl;
                v.batch_out = vd;
                v.batch_weight_bytes = std::uint64_t{vd} * v.row_bytes;
                if (o_codes_bytes + 2U * o_meta_bytes <= pr.o_bytes && q8::supported_sigmoid_gate_a8(v, pr.gate_bf16)) {
                    a8_drop(pr.o);
                    strix::ds41::enqueue_quantize_a8(pr.olat, H * kl, R, in_pitch, pr.codes, pr.deltas, pr.sums, s);
                    auto* o_base = reinterpret_cast<std::uint8_t*>(pr.o);
                    auto* o_codes = reinterpret_cast<std::int8_t*>(o_base);
                    auto* o_deltas = reinterpret_cast<float*>(o_base + o_codes_bytes);
                    auto* o_sums = reinterpret_cast<std::int32_t*>(o_base + o_codes_bytes + o_meta_bytes);
                    const q8::A8Output dst{o_codes, o_deltas, o_sums, out_pitch};
                    q8::enqueue_sigmoid_gate_a8<glu::DeclaredExp, glu::Round::bf16>(v, dst, pr.gate_bf16, s);
                    check(hipGetLastError(), "q8a8 sigmoid gate a8 launch");
                    a8_pre.a8 = strix::ops::a8::Rows{o_codes, o_deltas, o_sums, out_pitch};
                    a8_pre.x = pr.o;
                    a8_pre.rows = R;
                    a8_pre.width = H * vd;
                    v_b_fused_a8 = true;
                }
            }
            if (!v_b_fused_a8) {
                // pf_store_epilogue: each head's product rounds its vd columns in the GEMM's store (batched form, no bias); the H
                // products cover the R x H*vd rows once, so this is the separate pass's function on the same FP32 sums: same bits.
                q8a8_rows(vb.p, kl, vd, R, pr.olat, H * kl, pr.o, H * vd, H, kl, vd, pf_store_epilogue);
                if (!pf_store_epilogue) glu::launch_epilogue<glu::Round::bf16>(pr.o, nullptr, n, n, pr.o, s);
            }
        }
        if (v_b_fused_a8) {
            linear_rows(out_name, pr.o, H * vd, c.hidden, R, pr.f);
            a8_pre.x = nullptr;
        } else if (use_gate_bf16) {
            const std::uint32_t pitch = strix::a8_row_pitch(H * vd);
            a8_pre.a8 = strix::ops::a8::Rows{pr.codes, pr.deltas, pr.sums, pitch};
            strix::ops::a8::launch_quantize_rows(
                strix::ops::a8::SigmoidGateBf16<glu::DeclaredExp, glu::Round::bf16>{pr.o, pr.gate_bf16},
                H * vd, R, a8_pre.a8, s);
            check(hipGetLastError(), "pre-op A8 rows launch");
            a8_pre.x = pr.o;
            a8_pre.rows = R;
            a8_pre.width = H * vd;
            linear_rows(out_name, pr.o, H * vd, c.hidden, R, pr.f);
            a8_pre.x = nullptr;
        } else {
            linear_rows_pre(
                out_name, strix::ops::a8::SigmoidGate<glu::DeclaredExp, glu::Round::bf16>{pr.o, pr.gate},
                [&] { glu::launch_sigmoid_gate<glu::DeclaredExp, glu::Round::bf16>(pr.o, pr.gate, n, pr.o, s); }, pr.o, H * vd, c.hidden, R, pr.f);
        }
        norm_rows(pr.f, t(blk(l, "post_attention_norm.weight")).f(), c.hidden, R, pr.f);
        check(hipGetLastError(), "attention rows launch");
    }

    // Routed experts of the window on the shared grouped prefill core (known_rows::enqueue_prefill via WeightOperand:
    // K-quant FP16/A8 envelope or native int4_g128 A8 iu8 WMMA form 71): raw slot dots pr.rawdots [R][top_k][latent].
    // Returns true when each raw slot dot has already been rounded to BF16 by the down kernel's store epilogue.
    bool experts_rows(std::uint32_t l, std::uint32_t R) {
        if (tp.ep2_sharded) {
            throw std::logic_error(
                "hy4 hip forward: batched prefill requires all 512 experts resident "
                "(STRIX_HY4_TP_EP2=1 sharded trunk experts to rank-local half; run prefill before enable_tp or use --prompt-rows 0)");
        }
        if (l < w4a4_int4_layers.size() && w4a4_int4_layers[l]) {
            static const bool witness = [&] {
                std::fprintf(stderr, "hy4 routed prefill active: %s (rule=%s, phase_blocks=%u, nt_weights=%d)\n",
                             w4_int4::kContractIdentity, w4a4_int4_rule_name(w4a4_int4_rule),
                             w4a4_int4_phase_blocks, w4a4_int4_nt_weights ? 1 : 0);
                return true;
            }();
            (void)witness;
            const auto& bank = *w4a4_int4_layers[l];
            const auto lay = strix::q51_known_rows::scratch_layout(R, c.experts, c.top_k, true);
            const auto ptr = [&](std::uint64_t at) { return reinterpret_cast<unsigned*>(pr.csr + at); };
            check(hipMemsetAsync(pr.status, 0, std::size_t{R} * sizeof(*pr.status), s), "w4a4 int4 status clear");
            W4A4CsrPolicy::View csr_in{
                pr.ids, pr.rw, pr.status, c.top_k,
                {ptr(lay.header), ptr(lay.offsets), ptr(lay.touched), ptr(lay.rows), ptr(lay.slots),
                 ptr(lay.batch_experts), ptr(lay.batch_begins)}};
            check(W4A4CsrPlan::enqueue(csr_in, R, c.experts, c.top_k, w4_int4::kBatchCap, pr.w4a4_csr_scratch, s),
                  "w4a4 int4 prefill CSR");
            const unsigned assignments = R * c.top_k;
            const unsigned max_batches =
                std::min(assignments, c.experts + (assignments + w4_int4::kBatchCap - 1U) / w4_int4::kBatchCap);
            w4_int4::PrefillLaunchArgs args{};
            args.bank = &bank;
            args.input = pr.zb;
            args.input_row_stride_bytes = std::size_t{c.latent} * sizeof(std::uint16_t);
            args.input_bf16 = true;
            args.csr = {csr_in.csr.summary, csr_in.csr.rows, csr_in.csr.slots, csr_in.csr.experts, csr_in.csr.begins};
            args.rows = R;
            args.assignments = assignments;
            args.max_batches = max_batches;
            args.swiglu_limit = c.swiglu_limit;
            args.workspace = pr.w4a4_int4_ws;
            args.workspace_bytes = pr.w4a4_int4_ws_bytes;
            args.compact_bf16 = pr.compact_dots != nullptr;
            args.rawdots = args.compact_bf16 ? static_cast<void*>(pr.compact_dots) : static_cast<void*>(pr.rawdots);
            args.rawdots_row_stride_bytes = strix::moe_route_row_bytes(c.latent, c.top_k, args.compact_bf16);
            args.status = pr.status;
            args.nontemporal_weights = w4a4_int4_nt_weights;
            args.phase_blocks = w4a4_int4_phase_blocks;
            check(w4_int4::enqueue_prefill_w4a4_stage64(args, s), "w4a4 int4 prefill launch");
            strix::core::enqueue_first_nonzero_u32(pr.status, R, pr.layer_fault + l, s);
            check(hipGetLastError(), "w4a4 int4 prefill status fold launch");
            return false;
        }
        namespace kr = strix::moe_q4k_a8::known_rows;
        const auto& wg = t(blk(l, "ffn_gate_exps.weight"));
        const auto& wu = t(blk(l, "ffn_up_exps.weight"));
        const auto& wd = t(blk(l, "ffn_down_exps.weight"));
        const a8::WeightOperand gate_op = weight_operand_of(wg.type);
        const a8::WeightOperand up_op = weight_operand_of(wu.type);
        const a8::WeightOperand down_op = weight_operand_of(wd.type);
        const bool is_int4_g128 = gate_op == a8::WeightOperand::int4_g128 &&
                                  up_op == a8::WeightOperand::int4_g128 &&
                                  down_op == a8::WeightOperand::int4_g128;
        if (int4_g128_fp32_ref && is_int4_g128) {
            if (pr.compact_dots != nullptr)
                throw std::logic_error("hy4 hip forward: STRIX_HY4_INT4_G128_FP32_REF does not support compact BF16 rawdots");
            check(hipMemsetAsync(pr.status, 0, std::size_t{R} * sizeof(*pr.status), s), "int4_g128 ref status clear");
            const a8::Int4G128Fp32RefShape rs{c.latent, c.expert_ff, c.experts, c.top_k, R};
            const a8::Int4G128Fp32RefBindings rb{pr.zb, wg.p, wu.p, wd.p, pr.ids, nullptr, pr.hout, pr.rawdots, nullptr, pr.status};
            a8::enqueue_int4_g128_fp32_reference(rs, a8::InputKind::bf16, c.swiglu_limit, rb, s);
            strix::core::enqueue_first_nonzero_u32(pr.status, R, pr.layer_fault + l, s);
            check(hipGetLastError(), "int4_g128 ref prefill status fold launch");
            return false;
        }
        const std::uint64_t K = c.top_k, I = c.expert_ff, L = c.latent;
        a8::Request rq;
        rq.enabled = true;
        rq.approved_numerical_identity = a8::numerical_identity_for_gate(gate_op);
        rq.input = a8::InputKind::bf16;
        rq.shape = {c.latent, c.expert_ff, c.experts, c.top_k, R};
        rq.gate_type = a8::ggml_type_of(gate_op);
        rq.up_type = a8::ggml_type_of(up_op);
        rq.gate_operand = gate_op;
        rq.up_operand = up_op;
        rq.swiglu_limit = c.swiglu_limit;
        kr::PrefillRows v;
        v.input = {pr.zb, L * 2U};
        v.routes = {pr.ids, K * 4U};
        v.route_weights = {pr.rw, K * 4U};
        v.codes = {pr.mcodes, L};
        v.deltas = {pr.mdeltas, L / 32U * 4U};
        v.sums = {pr.msums, L / 32U * 4U};
        v.status = {pr.status, sizeof(*pr.status)};
        v.output = is_int4_g128 ? kr::StridedRows<float>{nullptr, 0U}
                                : kr::StridedRows<float>{pr.hout, K * 2U * I * 4U};
        // The ordered combine below overwrites every accumulator after the
        // status check. Other forms can use this storage for their prologue.
        v.clear = {pr.acc, L * 4U};
        v.down_codes = {pr.dcodes, K * I};
        v.down_deltas = {pr.ddeltas, K * I / 32U * 4U};
        v.down_sums = {pr.dsums, K * I / 32U * 4U};
        v.route_bf16 = pr.compact_dots != nullptr;
        v.rawdots = {v.route_bf16 ? reinterpret_cast<float*>(pr.compact_dots) : pr.rawdots,
                     strix::moe_route_row_bytes(c.latent, c.top_k, v.route_bf16)};
        v.rawdots_bf16 = !v.route_bf16 && pf_store_epilogue;  // each expert's Linear output rounded in the down kernel's store (ffn_rows skips its pass)
        const auto lay = strix::q51_known_rows::scratch_layout(R, c.experts, c.top_k, true);
        const auto ptr = [&](std::uint64_t at) { return reinterpret_cast<unsigned*>(pr.csr + at); };
        v.csr = {ptr(lay.header), ptr(lay.offsets), ptr(lay.touched), ptr(lay.rows), ptr(lay.slots), ptr(lay.batch_experts), ptr(lay.batch_begins)};
        // Integer W4A4 rot body on the layers the a4_policy keeps at A4 (the plain form 3; the raw slot dots and the combine
        // stay this model's). The route check admits the call (rows, top-k, stored down type; BF16-compact dots decline).
        const strix::moe_core::grouped_iu4_g64::LayerImage* w4a4 = nullptr;
        if (!is_int4_g128 && pf_w4a4 && l < w4a4_layers.size() && w4a4_layers[l] && !v.route_bf16 &&
            kr::prefill_w4a4_route(rq, R, wd.type, 3, w4a4_layers[l]->down_a4))
            w4a4 = &*w4a4_layers[l];
        int form = 3;
        if (is_int4_g128) {
            static const bool witness = [] {
                std::fprintf(stderr, "hy4 routed prefill active: %s\n", a8::int4_g128_prefill_a8_identity.data());
                return true;
            }();
            (void)witness;
            form = a8::int4_g128_a8_prefill_form;
        } else {
            const bool use_a8 = pf_expert_a8 && !w4a4 &&
                a8::kquant_gate_a8_supported(c.latent, c.expert_ff, c.experts, c.top_k, R, rq.gate_type, rq.up_type,
                                             a8::ggml_type_of(down_op));
            if (use_a8) {
                static const bool witness = [] {
                    std::fprintf(stderr, "hy4 routed prefill active: %s\n", a8::kquant_gate_a8_identity.data());
                    return true;
                }();
                (void)witness;
            }
            form = use_a8 ? a8::kquant_gate_a8_form : 3;
        }
        const auto clear = a8::raw_slot_clear_words(c.latent, rq.gate_type, rq.up_type, a8::ggml_type_of(down_op), form, w4a4 != nullptr);
        kr::enqueue_prefill(rq, v, R, clear, wg.p, wu.p, down_op, wd.p, s, form, {}, w4a4);
        check(hipGetLastError(), "grouped expert prefill launch");
        // Fold per-row expert status on device into pr.layer_fault[l]; checked once at the end of prefill_window
        // instead of stalling the GPU with 41 hipStreamSynchronize calls per window.
        strix::core::enqueue_first_nonzero_u32(pr.status, R, pr.layer_fault + l, s);
        check(hipGetLastError(), "expert rows status fold launch");
        return v.rawdots_bf16;
    }

    void ffn_rows(std::uint32_t l, std::uint32_t R) {  // pr.xn -> pr.f
        namespace dcr = strix::attn_core::cache_rows;
        const std::uint32_t h = c.hidden;
        if (c.dense[l]) {
            if (!linear_rows_glu_down(blk(l, "ffn_gate.weight"), blk(l, "ffn_up.weight"), blk(l, "ffn_down.weight"),
                                      pr.xn, h, c.dense_ff, R, pr.f)) {
                linear_rows(blk(l, "ffn_gate.weight"), pr.xn, h, c.dense_ff, R, pr.g);
                linear_rows(blk(l, "ffn_up.weight"), pr.xn, h, c.dense_ff, R, pr.up);
                linear_rows_pre(
                    blk(l, "ffn_down.weight"), strix::ops::a8::Swiglu<glu::DeclaredExp, glu::Round::bf16>{pr.g, pr.up, glu::no_clamp},
                    [&] { glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(pr.g, pr.up, std::size_t{R} * c.dense_ff, glu::no_clamp, pr.act, s); },
                    pr.act, c.dense_ff, h, R, pr.f);
            }
        } else {
            const std::uint64_t K = c.top_k, L = c.latent;
            if (const auto router = blk(l, "ffn_gate_inp.weight"); !router_rows_wmma(router, R, pr.rlog))
                linear_rows(router, pr.xn, h, c.experts, R, pr.rlog, false);
            strix::moe_core::enqueue_route_wave<preset::route, glu::DeclaredExp>(pr.rlog, t(blk(l, "exp_probs_b.bias")).f(), pr.ids, pr.rw, R, s);
            strix::moe_core::route_tap(l, R, c.top_k, c.experts, pr.ids, pr.rw, s);
            if (rot_moe_active(l)) {
                linear_rows(blk(l, "ffn_routed_down.weight"), pr.xn, h, c.latent, R, pr.z);
                for (std::uint32_t row0 = 0U; row0 < R; row0 += rot_moe.cap_rows) {
                    const std::uint32_t tile_r = std::min(rot_moe.cap_rows, R - row0);
                    float* const tile_raw = rot_moe.raw_tile != nullptr ? rot_moe.raw_tile : pr.rawdots;
                    experts_rot_lut(l, tile_r, pr.z + std::size_t{row0} * L, pr.ids + std::size_t{row0} * K, tile_raw);
                    strix::moe_core::enqueue_combine_rounded_eo<strix::moe::CombineForm::bf16_steps, 16U, 1536U>(
                        pr.rw + std::size_t{row0} * K, tile_raw, nullptr, pr.acc + std::size_t{row0} * L, tile_r, s);
                }
            } else {
                const auto rd_name = blk(l, "ffn_routed_down.weight");
                const auto& rd_w = t(rd_name);
                if (pf_store_epilogue && !window_q8_f16 && rot_dense.count(rd_name) == 0U && rd_w.type == 8U &&
                    rd_w.dims.at(0) == h && rd_w.bytes == row_bytes(8U, h) * c.latent) {
                    a8_drop(pr.z);
                    q8a8_rows(rd_w.p, h, c.latent, R, pr.xn, h, nullptr, c.latent, 1U, 0U, 0U, false, nullptr, pr.zb);
                } else {
                    linear_rows(rd_name, pr.xn, h, c.latent, R, pr.z);
                    check(dcr::store_rows({pr.z, L, nullptr, 0U, R, {c.latent, 0U}, pr.zb, flag}, s), "expert input rows (bf16)");
                }
                const bool rounded_in_down = experts_rows(l, R);
                if (pr.compact_dots) {
                    strix::moe_core::enqueue_combine_compact_bf16(pr.rw, pr.compact_dots, pr.acc, R, c.top_k, c.latent, s);
                } else {
                    if (!rounded_in_down)
                        glu::launch_epilogue<glu::Round::bf16>(pr.rawdots, nullptr, L, R * K * L, pr.rawdots, s);
                    strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 16U, 1536U>(
                        pr.rw, pr.rawdots, nullptr, pr.acc, R, s);
                }
            }
            linear_rows(blk(l, "ffn_routed_up.weight"), pr.acc, c.latent, h, R, pr.routed);
            if (!linear_rows_glu_down(blk(l, "ffn_gate_shexp.weight"), blk(l, "ffn_up_shexp.weight"),
                                      blk(l, "ffn_down_shexp.weight"), pr.xn, h, c.shared_ff, R, pr.shared)) {
                linear_rows(blk(l, "ffn_gate_shexp.weight"), pr.xn, h, c.shared_ff, R, pr.g);
                linear_rows(blk(l, "ffn_up_shexp.weight"), pr.xn, h, c.shared_ff, R, pr.up);
                linear_rows_pre(
                    blk(l, "ffn_down_shexp.weight"), strix::ops::a8::Swiglu<glu::DeclaredExp, glu::Round::bf16>{pr.g, pr.up, glu::no_clamp},
                    [&] { glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(pr.g, pr.up, std::size_t{R} * c.shared_ff, glu::no_clamp, pr.act, s); },
                    pr.act, c.shared_ff, h, R, pr.shared);
            }
            strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(nullptr, pr.routed, pr.shared, pr.f, R, s);
        }
        norm_rows(pr.f, t(blk(l, "post_ffw_norm.weight")).f(), h, R, pr.f);
        check(hipGetLastError(), "ffn rows launch");
    }

    // One window [p0, p0 + R) whose tokens are already in `tokens`; head = the last row's logits.
    // resident: X rows stay in pr.x0 across consecutive layer ranges of one window (no seam copies); keep_engram: the
    // window's Engram rows stay queued for its later ranges (released by the last range or engram_release_all).
    void prefill_window(std::uint32_t p0, std::uint32_t R, bool head, bool resident = false, bool keep_engram = false,
                        const std::function<void()>& prefetch_next = {}, bool resident_attn_ready_in = false,
                        bool resident_engram_off_in = false) {
        struct PromptScope {
            bool& active;
            ~PromptScope() { active = false; }
        } projection_scope{window_q8_f16};
        window_q8_f16 = prompt_q8_f16;
        cancel_bonus_engram();
        engram_submit(p0, R, [this](std::uint32_t q) { return tokens[q]; });  // no-op when prefill() queued it ahead
        struct EngramRelease {  // after the window sync below (or on a throw): the uploads have consumed the rows
            Impl& m;
            std::uint32_t at;
            bool keep;
            int exceptions = std::uncaught_exceptions();
            ~EngramRelease() {
                const bool failed = std::uncaught_exceptions() > exceptions;
                if (failed && m.engram_windows.contains(at)) (void)hipStreamSynchronize(m.s);
                if (failed || !keep) m.engram_windows.erase(at);
            }
        } engram_release_guard{*this, p0, keep_engram};
        const auto window = engram_windows.find(p0);
        if (prefetch_next && window == engram_windows.end()) prefetch_next();
        auto mark = std::chrono::steady_clock::now();
        if (!resident || first == 0U)
            check(hipMemsetAsync(pr.layer_fault, 0, std::size_t{c.layers} * sizeof(std::uint64_t), s), "expert layer fault clear");
        const std::size_t n = 4U * std::size_t{c.hidden};
        if (first == 0U) {
            const auto& te = t("token_embd.weight");
            std::vector<std::uint32_t> four(4U * std::size_t{R});
            for (std::size_t i = 0; i < four.size(); ++i) four[i] = tokens[p0 + i / 4U];
            launch_hip_embedding_rows({te.p, te.type, c.hidden, c.vocab}, HipActivationStorage::fp32, four, pr.x0, c.hidden, s);
            glu::launch_epilogue<glu::Round::bf16>(pr.x0, nullptr, n * R, n * R, pr.x0, s);
            splice_image_embeddings_range(slot_image(bound), tokens.data() + p0, p0, R, 4U, pr.x0);
        } else if (!resident) {  // X rows of the previous stage (layer pipeline seam); resident: already in pr.x0
            if (seam_bf16) {
                const std::size_t total = n * R;
                const std::size_t half = total / 2U;
                check(xbw::enqueue_place({static_cast<const std::uint16_t*>(seam), half, 0U, half, half, 1U, pr.x0, total}, s),
                      "seam rows in (bf16)");
            } else {
                check(hipMemcpyAsync(pr.x0, seam, n * R * 4U, hipMemcpyDeviceToDevice, s), "seam rows in");
            }
        }
        sync_time(times.embed, mark);
        bool engram_any_off = resident && first != 0U ? resident_engram_off_in : false;
        if ((!resident || first == 0U) && window != engram_windows.end() && pr.gate_off_host != nullptr) {
            for (std::uint32_t r = 0; r < R; ++r) {
                const bool masked = engram_position_off(p0 + r, tokens[p0 + r]);
                pr.gate_off_host[r] = masked ? 1U : 0U;
                engram_any_off = engram_any_off || masked;
            }
            if (engram_any_off)
                check(hipMemcpyAsync(pr.gate_off, pr.gate_off_host, R, hipMemcpyHostToDevice, s), "engram gate-off upload");
        }
        if (resident && last != c.layers) res_engram_any_off = engram_any_off;
        bool attn_ready = resident && resident_attn_ready_in;
        for (std::uint32_t l = first; l < last; ++l) {
            const auto found = std::find(c.engram_layers.begin(), c.engram_layers.end(), l);
            if (found != c.engram_layers.end()) {
                const auto ordinal = static_cast<std::uint32_t>(found - c.engram_layers.begin());
                engram_rows_stage(l, ordinal, p0, R, engram_any_off);
                auto& reads = window->second.reads;
                reads.submit_next([&](std::size_t next) {
                    return engram_window_requests(static_cast<std::uint32_t>(next), p0, R,
                                                  [this](std::uint32_t q) { return tokens[q]; });
                });
                if (prefetch_next && reads.final_layer(ordinal)) prefetch_next();
                sync_time(times.engram, mark);
            }
            if (!attn_ready) {
                hc_mix_collapse_norm<kSub>(pr.x0, t(blk(l, "hc_attn_fn.weight")).f(),
                                           t(blk(l, "hc_attn_base.weight")).f(),
                                           t(blk(l, "hc_attn_scale.weight")).f(),
                                           t(blk(l, "attn_norm.weight")).f(), R, pr.mix, pr.partial, pr.u, pr.xn,
                                           "hc site rows", &a8_xn);
            }
            attention_rows(l, p0, R);
            hc_expand_mix_collapse_norm<kSub, kSub>(pr.f, pr.x0, pr.mix, t(blk(l, "hc_ffn_fn.weight")).f(),
                                                    t(blk(l, "hc_ffn_base.weight")).f(),
                                                    t(blk(l, "hc_ffn_scale.weight")).f(),
                                                    t(blk(l, "ffn_norm.weight")).f(), R, pr.x1, pr.mix, pr.partial,
                                                    pr.u, pr.xn, "hc expand+ffn rows", &a8_xn);
            std::swap(pr.x0, pr.x1);
            sync_time(times.attention, mark);
            ffn_rows(l, R);
            const bool fuse_next = (l + 1U < last || (resident && l + 1U < c.layers)) && !is_engram_layer(l + 1U);
            if (fuse_next) {
                hc_expand_mix_collapse_norm<kSub, kSub>(pr.f, pr.x0, pr.mix,
                                                        t(blk(l + 1U, "hc_attn_fn.weight")).f(),
                                                        t(blk(l + 1U, "hc_attn_base.weight")).f(),
                                                        t(blk(l + 1U, "hc_attn_scale.weight")).f(),
                                                        t(blk(l + 1U, "attn_norm.weight")).f(), R, pr.x1, pr.mix,
                                                        pr.partial, pr.u, pr.xn, "hc expand+next_attn rows", &a8_xn);
                attn_ready = true;
            } else {
                check(hcc::enqueue_expand<kSub>(hcc::SubSum{pr.f, nullptr, nullptr}, pr.x0, pr.mix, R, c.hidden,
                                                pr.x1, s),
                      "hc expand rows");
                attn_ready = false;
            }
            std::swap(pr.x0, pr.x1);
            sync_time(times.ffn, mark);
        }
        if (resident && last != c.layers) res_attn_ready = attn_ready;
        if (last != c.layers && !resident) {  // X rows for the next stage (layer pipeline seam)
            if (seam_bf16) {
                check(xbw::enqueue_pack(pr.x0, static_cast<std::uint16_t*>(seam), n * R, flag, s), "seam rows out (bf16)");
            } else {
                check(hipMemcpyAsync(seam, pr.x0, n * R * 4U, hipMemcpyDeviceToDevice, s), "seam rows out");
            }
        }
        if (head) {
            const float* xl = pr.x0 + std::size_t{R - 1U} * n;
            hc_mix_collapse_norm<kHead>(xl, t("output_hc_fn.weight").f(), t("output_hc_base.weight").f(),
                                        t("output_hc_scale.weight").f(), t("output_norm.weight").f(), 1U, mixh, partial,
                                        u, xn, "head site");
            linear("output.weight", xn, c.hidden, c.vocab, logits_d, false);
            check(hipMemcpyAsync(logits.data(), logits_d, logits.size() * 4U, hipMemcpyDeviceToHost, s), "logits read");
        }
        // In resident window-ring mode, defer fault/flag readback and stream synchronization to the window's final
        // layer so consecutive layers stay queued on GPU without per-layer pipeline drains.
        const bool defer_sync = resident && last != c.layers && !head && !timing;
        if (!defer_sync) {
            std::uint32_t bad_local = 0;
            std::uint32_t* const bad_dst = pr.flag_host ? pr.flag_host : &bad_local;
            std::uint64_t* const fault_dst = pr.layer_fault_host ? pr.layer_fault_host : layer_fault_host.data();
            check(hipMemcpyAsync(bad_dst, flag, 4, hipMemcpyDeviceToHost, s), "flag read");
            check(hipMemcpyAsync(fault_dst, pr.layer_fault, std::size_t{c.layers} * sizeof(std::uint64_t),
                                 hipMemcpyDeviceToHost, s), "expert layer fault read");
            check(hipStreamSynchronize(s), "window sync");
            sync_time(times.head, mark);
            const std::uint32_t bad = *bad_dst;
            const std::uint32_t fault_lo = resident ? 0U : first;
            for (std::uint32_t l = fault_lo; l < last; ++l) {
                if (fault_dst[l] != 0ULL) {
                    const auto mask = static_cast<std::uint32_t>(fault_dst[l] & 0xffffffffULL);
                    const auto row = static_cast<std::uint32_t>(fault_dst[l] >> 32U);
                    throw std::runtime_error("hy4 hip forward: layer " + std::to_string(l) + " expert prefill status " +
                                             std::to_string(mask) + " at window row " + std::to_string(row));
                }
            }
            if (bad & bf16_wire::kInexactFlag)
                throw std::runtime_error("hy4 hip forward: a layer-pipeline seam value is not a bfloat16 (exact wire refused)");
            if (bad) throw std::runtime_error("hy4 hip forward: non-finite value in a cache / operand row (prompt window)");
        }
    }

    const std::vector<float>& prefill(const std::vector<std::uint32_t>& prompt) {
        if (first != 0U || last != c.layers) throw std::runtime_error("hy4 hip forward: the batched prompt runs on a whole-model rank");
        return prefill_range(prompt, nullptr);
    }

    // The batched prompt over this forward's layer range [first, last): one plan (prompt_plan: lead steps, windows, tail
    // steps) and one per-unit work for the whole model and for a stage of a layer split. The cut is the only policy:
    // `hand` (null on a whole-model rank) brings a unit's X rows in before it on a range without the embedding and takes
    // them out after it on a range without the head. Every unit's rows are computed as in the one-node prefill, so a
    // layer split at the same rmax holds the one-node bits (stage-plan invariant, hy4_hip_plan.hpp).
    const std::vector<float>& prefill_range(const std::vector<std::uint32_t>& prompt, const Forward::SeamHand* hand) {
        const bool takes = first != 0U, gives = last != c.layers;
        if ((takes || gives) && (hand == nullptr || rmax == 0U || seam == nullptr))
            throw std::logic_error("hy4 hip forward: a layer-range prompt needs prompt rows and a seam hand");
        if (prompt.empty()) throw std::invalid_argument("hy4 hip forward: empty prompt");
        if (pos + prompt.size() > context) throw std::runtime_error("hy4 hip forward: context full");
        const auto plan = prompt_plan(pos, static_cast<std::uint32_t>(prompt.size()), rmax);
        const std::size_t n = 4U * std::size_t{c.hidden};
        const std::size_t wire_row_bytes = seam_wire_row_bytes();
        std::vector<float> state;
        std::vector<std::byte> wire_row, rows_wire;
        if (takes) state.resize(n);
        if (seam_bf16 && (takes || gives)) wire_row.resize(wire_row_bytes);
        const std::vector<float>* out = &empty;
        std::size_t i = 0;
        auto unit_step = [&](std::uint32_t id) {  // one position; its X row crosses the cut by the hand
            if (takes) {
                if (seam_bf16) {
                    hand->receive(wire_row);
                    strix::pair::layers::unpack_seam_bf16_exact(wire_row, std::span<float>(state));
                } else {
                    hand->receive(std::as_writable_bytes(std::span(state)));
                }
            }
            out = &step(id, state);
            if (gives) {
                if (seam_bf16) {
                    strix::pair::layers::pack_seam_bf16_exact(std::span<const float>(state), wire_row);
                    hand->send(wire_row);
                } else {
                    hand->send(std::as_bytes(std::span(state)));
                }
            } else {
                prompt_hidden_step();
            }
        };
        for (std::uint32_t k = 0; k < plan.lead; ++k) unit_step(prompt[i++]);
        const auto start = std::chrono::steady_clock::now();
        StepTimes sum{};
        struct EngramReleaseAll {  // a failed window leaves no queued rows behind (the next prompt may reuse a position)
            Impl& m;
            ~EngramReleaseAll() { m.engram_release_all(); }
        } engram_release_guard{*this};
        for (std::size_t wi = 0; wi < plan.windows.size(); ++wi) {
            const auto win = plan.windows[wi];
            if (win.p0 != pos) throw std::logic_error("hy4 hip forward: prompt plan position");
            for (std::uint32_t r = 0; r < win.rows; ++r) {
                if (prompt[i] >= c.vocab) throw std::invalid_argument("hy4 hip forward: token outside the vocabulary");
                tokens.push_back(prompt[i++]);
            }
            if (tokens.size() != std::size_t{win.p0} + win.rows) throw std::logic_error("hy4 hip forward: prompt history position");
            engram_submit(win.p0, win.rows, [this](std::uint32_t q) { return tokens[q]; });
            std::function<void()> next_engram;
            if (wi + 1U < plan.windows.size()) {
                const auto next_win = plan.windows[wi + 1U];
                const std::size_t have = tokens.size();
                bool ids_ok = next_win.p0 == win.p0 + win.rows && i + next_win.rows <= prompt.size();
                for (std::uint32_t r = 0; ids_ok && r < next_win.rows; ++r) ids_ok = prompt[i + r] < c.vocab;
                if (ids_ok) {
                    auto submit = [this, &prompt, next_win, have, i] {
                        engram_submit(next_win.p0, next_win.rows, [this, &prompt, have, i](std::uint32_t q) {
                            return q < have ? tokens[q] : prompt[i + (q - have)];
                        });
                    };
                    if (engram_stagger) next_engram = submit;
                    else submit();
                }
            }
            times = {};
            const bool head = !gives && wi + 1U == plan.windows.size() && plan.tail == 0U;
            const std::size_t bytes = wire_row_bytes * win.rows;
            if (takes) {  // the window's X rows from the previous range into the seam (prefill_window reads them there)
                rows_wire.resize(bytes);
                hand->receive(rows_wire);
                check(hipMemcpyAsync(seam, rows_wire.data(), bytes, hipMemcpyHostToDevice, s), "range rows in");
            }
            const auto tw0 = std::chrono::steady_clock::now();
            prefill_window(win.p0, win.rows, head, false, false, next_engram);
            const auto tw1 = std::chrono::steady_clock::now();
            if (gives) {  // prefill_window left the window's X rows in the seam (synchronised at its end)
                rows_wire.resize(bytes);
                check(hipMemcpy(rows_wire.data(), seam, bytes, hipMemcpyDeviceToHost), "range rows out");
                hand->send(rows_wire);
            } else {
                prompt_hidden_rows(win.p0, win.rows, true, i < prompt.size() ? &prompt[i] : nullptr);
            }
            if (pf_trace) {  // STRIX_HY4_PF_TRACE: window and drafter-feed walls (the feed synchronised)
                check(hipStreamSynchronize(s), "trace sync");
                const auto tw2 = std::chrono::steady_clock::now();
                std::cerr << "pf trace window p0=" << win.p0 << " rows=" << win.rows << " window_ms="
                          << std::chrono::duration<double, std::milli>(tw1 - tw0).count() << " feed_ms="
                          << std::chrono::duration<double, std::milli>(tw2 - tw1).count() << " sink=" << (nx.sink ? 1 : 0) << '\n';
            }
            pos += win.rows;
            sum.embed += times.embed; sum.engram += times.engram; sum.attention += times.attention; sum.ffn += times.ffn; sum.head += times.head;
            if (head) out = &logits;
        }
        sum.total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        // Layer splits exchange one seam row per step. A whole-model pass can
        // commit the entire causal window here, including its Engram history.
        const auto width = std::min(vr.max, rows::kMaxVerifyRows);
        const bool can_feed = !nx.sink || (nx.ph && rmax >= width);
        if (tail_verify && !takes && !gives && width != 0U && can_feed && plan.tail < kPromptRule.min_rows) {
            for (auto left = plan.tail; left != 0U;) {
                const auto count = std::min(left, width);
                const auto p0 = pos;
                const bool final_pass = count == left;
                // Require full device logits even with a split TP head.
                forward_rows({prompt.data() + i, count}, false, final_pass);
                commit_rows(count);
                // The drafter can reuse vr.xn before it consumes the last teacher row.
                if (nx.sink)
                    check(hipMemcpyAsync(nx.ph, vr.xn, std::size_t{count} * c.hidden * sizeof(float),
                                         hipMemcpyDeviceToDevice, s), "prompt tail hidden copy");
                if (final_pass) {
                    const auto* row = vr.logits + std::size_t{count - 1U} * c.vocab;
                    check(hipMemcpyAsync(logits.data(), row, logits.size() * sizeof(float), hipMemcpyDeviceToHost, s),
                          "prompt tail logits read");
                    check(hipStreamSynchronize(s), "prompt tail logits sync");
                    out = &logits;
                }
                if (nx.sink) nx.sink(nx.ph, p0, count);
                i += count;
                left -= count;
            }
        } else {
            for (std::uint32_t k = 0; k < plan.tail; ++k) unit_step(prompt[i++]);
        }
        times = sum;  // the windows' stage sums (the lead / tail steps are not included)
        return *out;
    }

    // One window of the shared layer pipeline on this stage (hy4_hip_plan stage_window_plan): the rows form over the
    // admissible head (input / output rows through `seam` on a partial range), single steps for the tail (< 16 rows,
    // their X rows through the same seam rows by host copy).
    const std::vector<float>& stage_window(std::span<const std::uint32_t> win, std::uint32_t start, bool head) {
        if (rmax == 0U) throw std::runtime_error("hy4 hip forward: the layer pipeline needs prompt rows");
        if (start != pos) throw std::logic_error("hy4 hip forward: stage window position");
        if (head && last != c.layers) throw std::logic_error("hy4 hip forward: head window on a stage without the head");
        if (pos + win.size() > context) throw std::runtime_error("hy4 hip forward: context full");
        const auto plan = stage_window_plan(start, static_cast<std::uint32_t>(win.size()), rmax);
        const std::size_t n = 4U * std::size_t{c.hidden};
        const std::vector<float>* out = &empty;
        std::size_t i = 0;
        for (const auto& pw : plan.windows) {  // at most one (rows <= rmax)
            for (std::uint32_t r = 0; r < pw.rows; ++r) {
                if (win[i] >= c.vocab) throw std::invalid_argument("hy4 hip forward: token outside the vocabulary");
                tokens.push_back(win[i++]);
            }
            times = {};
            const bool last_rows = head && plan.tail == 0U;
            prefill_window(pw.p0, pw.rows, last_rows);
            pos += pw.rows;
            if (last_rows) out = &logits;
        }
        std::vector<float> state(n);
        std::vector<std::byte> wire(seam_bf16 ? bf16_wire::wire_bytes(n) : 0U);
        for (std::uint32_t k = 0; k < plan.tail; ++k, ++i) {
            if (first != 0U) {
                if (seam_bf16) {
                    check(hipMemcpyAsync(wire.data(), static_cast<const std::uint16_t*>(seam) + i * n, wire.size(),
                                         hipMemcpyDeviceToHost, s), "seam row in (bf16)");
                    check(hipStreamSynchronize(s), "seam row sync");
                    strix::pair::layers::unpack_seam_bf16_exact(wire, std::span<float>(state));
                } else {
                    check(hipMemcpyAsync(state.data(), static_cast<const float*>(seam) + i * n, n * 4U,
                                         hipMemcpyDeviceToHost, s), "seam row in");
                    check(hipStreamSynchronize(s), "seam row sync");
                }
            }
            out = &step(win[i], state);
            if (last != c.layers) {
                if (seam_bf16) {
                    strix::pair::layers::pack_seam_bf16_exact(std::span<const float>(state), wire);
                    check(hipMemcpyAsync(static_cast<std::uint16_t*>(seam) + i * n, wire.data(), wire.size(),
                                         hipMemcpyHostToDevice, s), "seam row out (bf16)");
                    check(hipStreamSynchronize(s), "seam row sync");
                } else {
                    check(hipMemcpyAsync(static_cast<float*>(seam) + i * n, state.data(), n * 4U,
                                         hipMemcpyHostToDevice, s), "seam row out");
                    check(hipStreamSynchronize(s), "seam row sync");
                }
            }
        }
        return head ? *out : empty;
    }

    const std::vector<float>& step(std::uint32_t token, std::vector<float>& state, bool greedy = false) {
        if (tp.ep2_sharded && (tp.world != 2U || !tp.ep2.active)) {
            throw std::logic_error(
                "hy4 hip forward: EP2-sharded trunk experts require active TP2 (all 512 experts not resident)");
        }
        if (pos >= context) throw std::runtime_error("hy4 hip forward: context full");
        if (token >= c.vocab) throw std::invalid_argument("hy4 hip forward: token outside the vocabulary");
        tokens.push_back(token);
        times = {};
        auto mark = std::chrono::steady_clock::now();
        const auto start = mark;
        TpEngramExchangeGuard engram_ex_guard(tp_engram_ex);
        bool step_engram_preloaded = false;
        auto engram_job = start_step_engram_async(pos, step_engram_preloaded);
        if (tp_engram_ex.active) tp_engram_ex.job = &engram_job;
        hpos = {pos, pos / kIdxRatio * kIdxRatio, pos / kIdxRatio, 0U};
        stage->pos = hpos;  // pinned: the copy does not wait for the stream
        check(hipMemcpyAsync(dpos, stage->pos.data(), sizeof hpos, hipMemcpyHostToDevice, s), "position upload");
        check(hipMemsetAsync(dstatus_all, 0, 8U * c.layers * 4U, s), "expert status clear");
        const std::size_t n = 4U * std::size_t{c.hidden};
        if (first == 0U) {
            const auto& te = t("token_embd.weight");
            const std::array<std::uint32_t, 4> four{token, token, token, token};
            launch_hip_embedding_rows({te.p, te.type, c.hidden, c.vocab}, HipActivationStorage::fp32, four, x0, c.hidden, s);
            glu::launch_epilogue<glu::Round::bf16>(x0, nullptr, n, n, x0, s);  // the BF16 embedding module's output
            splice_image_embeddings_range(slot_image(bound), &token, pos, 1U, 4U, x0);
        } else {
            if (state.size() != n) throw std::invalid_argument("hy4 hip forward: state size");
            check(hipMemcpyAsync(x0, state.data(), n * 4U, hipMemcpyHostToDevice, s), "state upload");
        }
        sync_time(times.embed, mark);
        VrowsGraphs::Programs* programs = nullptr;
        const auto* step_img = slot_image(bound);
        if (vrows_graphs && (tp.world == 1U || tp.width_graphs) && !timing && !strix::moe_core::route_tap_active() &&
            (!step_img || pos >= step_img->override_until)) {
            using strix::exec::WidthGraphKind;
            programs = vrows_graphs->programs({{WidthGraphKind::decode, 1U, greedy ? 1U : 2U}, x0, false, tp.world,
                                               tp.world == 2U && tp.ar85.active, tp.world == 2U && tp.ep2.active,
                                               tp.ownership_epoch});
        }
        bool attn_ready = false;
        bool head_ready = false;
        for (std::uint32_t l = first; l < last; ++l) {
            const auto found = std::find(c.engram_layers.begin(), c.engram_layers.end(), l);
            if (found != c.engram_layers.end()) {
                const auto ordinal = static_cast<std::uint32_t>(found - c.engram_layers.begin());
                engram(l, ordinal, x0, false, 0U, step_engram_preloaded, engram_wait_seq(engram_job, ordinal));
                sync_time(times.engram, mark);
            }
            if (!attn_ready) {
                hc_mix_collapse_norm<kSub>(x0, t(blk(l, "hc_attn_fn.weight")).f(),
                                           t(blk(l, "hc_attn_base.weight")).f(),
                                           t(blk(l, "hc_attn_scale.weight")).f(),
                                           t(blk(l, "attn_norm.weight")).f(), 1U, mix, partial, u, xn, "hc site");
            }
            attention(l);
            sync_time(times.attention, mark);
            if (tp.world == 2U) {
                run_step_ffn_tp(l, programs);
            } else {
                run_vrows_stage(programs, l - first, [&] {
                    hc_expand_mix_collapse_norm<kSub, kSub>(f, x0, mix, t(blk(l, "hc_ffn_fn.weight")).f(),
                                                            t(blk(l, "hc_ffn_base.weight")).f(),
                                                            t(blk(l, "hc_ffn_scale.weight")).f(),
                                                            t(blk(l, "ffn_norm.weight")).f(), 1U, x1, mix, partial, u,
                                                            xn, "hc expand+ffn");
                    ffn(l);
                    hc_step_ffn_out(l);
                });
            }
            attn_ready = (l + 1U < last && !is_engram_layer(l + 1U));
            if (l + 1U == last && last == c.layers) head_ready = true;
            sync_time(times.ffn, mark);
        }
        ++pos;
        std::uint32_t bad = 0;
        if (last == c.layers) {
            const auto vocab_rows = share(c.vocab);  // enable_tp: this rank's vocabulary rows, then the logits joined
            if (tp.world == 2U) {
                run_vrows_stage(programs, 2U * std::size_t{last - first}, [&] {
                    if (!head_ready) {
                        hc_mix_collapse_norm<kHead>(x0, t("output_hc_fn.weight").f(), t("output_hc_base.weight").f(),
                                                    t("output_hc_scale.weight").f(), t("output_norm.weight").f(), 1U,
                                                    mixh, partial, u, xn, "head site");
                    }
                    linear_rows("output.weight", xn, c.hidden, c.vocab, vocab_rows, logits_d, false);
                    if (greedy) {
                        // Exact 8 B split argmax across TP2 ranks (241.7 KB -> 8 B wire): bitwise identical to full gather +
                        // enqueue_hip_greedy_rows_device (lowest token on ties, NaN/Inf detection via status).
                        hipLaunchKernelGGL(strix::core::tp_join::tp_pick_finite_kernel, dim3(1U), dim3(1024U), 0U, s,
                                           logits_d + vocab_rows.first, static_cast<unsigned>(vocab_rows.count),
                                           static_cast<int>(vocab_rows.first), tp.pick + 2U * tp.rank);
                        check(hipGetLastError(), "tp split argmax pick");
                    }
                });
                if (greedy) {
                    tp_gather(tp.pick, 2U * sizeof(float));
                    hipLaunchKernelGGL(strix::core::tp_join::tp_pick_join_finite_kernel, dim3(1U), dim3(32U), 0U, s,
                                       tp.pick, 2U, &greedy_device_reply->token, &greedy_device_reply->status);
                    check(hipGetLastError(), "tp split argmax join");
                } else {
                    tp_gather(logits_d, vocab_rows.count * 4U);
                }
            } else {
                const auto run_head = [&] {
                    if (!head_ready) {
                        hc_mix_collapse_norm<kHead>(x0, t("output_hc_fn.weight").f(), t("output_hc_base.weight").f(),
                                                    t("output_hc_scale.weight").f(), t("output_norm.weight").f(), 1U,
                                                    mixh, partial, u, xn, "head site");
                    }
                    if (greedy && screened_head && screened_head->usable()) {
                        check(screened_head->enqueue(xn, greedy_device_reply, s), "screened head");
                    } else {
                        linear_rows("output.weight", xn, c.hidden, c.vocab, vocab_rows, logits_d, false);
                        if (greedy) {  // the shared device greedy row: first max, lowest token on ties (no logits copy)
                            const strix::ExecutionBufferAddress lg{{}, reinterpret_cast<std::uintptr_t>(logits_d), std::uint64_t{c.vocab} * 4U, 0U};
                            const strix::ExecutionBufferAddress pa{{}, reinterpret_cast<std::uintptr_t>(greedy_partials), greedy_bytes, 0U};
                            strix::enqueue_hip_greedy_rows_device(std::span<const strix::ExecutionBufferAddress>(&lg, 1U), c.vocab, pa, greedy_device_reply, s);
                        }
                    }
                };
                run_vrows_stage(programs, last - first, run_head);
            }
            if (!greedy) {
                check(hipMemcpyAsync(logits.data(), logits_d, logits.size() * 4U, hipMemcpyDeviceToHost, s), "logits read");
            }
        } else {
            state.resize(n);
            check(hipMemcpyAsync(state.data(), x0, n * 4U, hipMemcpyDeviceToHost, s), "state read");
        }
        check(hipMemcpyAsync(&bad, flag, 4, hipMemcpyDeviceToHost, s), "flag read");
        check(hipMemcpyAsync(stage->status, dstatus_all, 8U * c.layers * 4U, hipMemcpyDeviceToHost, s), "expert status read");
        check(hipStreamSynchronize(s), "step sync");
        engram_job.finish();
        sync_time(times.head, mark);
        times.total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        for (std::uint32_t l = first; l < last; ++l)  // the first layer whose A8 probe / down refused (as the per-layer check did)
            if (stage->status[8U * l] != 0U || stage->status[8U * l + 4U] != 0U)
                throw std::runtime_error("hy4 hip forward: layer " + std::to_string(l) + " expert status probe " +
                                         std::to_string(stage->status[8U * l]) + " down " + std::to_string(stage->status[8U * l + 4U]));
        if (bad & bf16_wire::kInexactFlag) throw std::runtime_error("hy4 hip forward: a TP join value is not a bfloat16 (exact wire refused)");
        if (bad) throw std::runtime_error("hy4 hip forward: non-finite value in a cache / operand row");
        if (greedy && last == c.layers) {
            if (greedy_reply->status != 0U) throw std::runtime_error("hy4 hip forward: non-finite logit (device greedy status)");
            greedy_token = greedy_reply->token;
        }
        return last == c.layers ? logits : empty;
    }

    // ---- next-token (MTP) block (Forward::nextn_rows; host oracle HostRef::nextn_step) ----------------------------------
    // Its caches at index c.layers of the per-layer arrays (the plan's layout of an indexed / sliding block), its output
    // rows and workspace. Called after allocate() / allocate_prompt() / allocate_verify() (ring sizes from rmax / vr.max).
    void allocate_nextn(bool round) {
        const std::uint32_t L = c.layers;
        const std::size_t h = c.hidden;
        if (c.nextn != 1U) throw std::runtime_error("hy4 hip forward: the pack has no next-token block");
        if (first != 0U || last != c.layers) throw std::logic_error("hy4 hip forward: the next-token block runs on a whole-model rank");
        if (L >= 64U) throw std::runtime_error("hy4 hip forward: next-token block id outside the decode staging");
        Config cx = c;  // the block's form appended to the per-layer arrays: layer_caches reads them by block id
        cx.heads.push_back(c.nextn_heads);
        cx.indexed.push_back(c.nextn_indexed);
        cx.dense.push_back(0U);
        const auto k = layer_caches(cx, L, context, rows::cache_rows(rmax, vr.max));
        latent_rows.push_back(k.latent);
        latent.push_back(alloc<std::uint16_t>(std::size_t{k.latent_rows} * k.latent.width));
        tk_rows.push_back(k.token_keys);
        tkeys.push_back(nullptr);
        gkeys.push_back(nullptr);
        if (indexed_of(L)) {
            if (!ik) throw std::runtime_error("hy4 hip forward: indexed next-token block without an indexed text layer (select scratch)");
            tkeys[L] = alloc<std::uint16_t>(std::size_t{k.token_rows} * k.token_keys.width);
            gkeys[L] = alloc<std::uint16_t>(std::size_t{group_cap} * kIdxDim);
            seq_bytes[tkeys[L]] = std::size_t{k.token_rows} * k.token_keys.width * 2U;
            seq_bytes[gkeys[L]] = std::size_t{group_cap} * kIdxDim * 2U;
        }
        seq_bytes[latent[L]] = std::size_t{k.latent_rows} * k.latent.width * 2U;
        if (round) {
            nx.round_feed = alloc<std::uint32_t>(Forward::kMtpRoundFeed);
            nx.round_picks = alloc<strix::HipGreedyRowsReply>(vr.max);
            check(hipMemsetAsync(nx.round_feed, 0, Forward::kMtpRoundFeed * sizeof(std::uint32_t), s), "MTP feed clear");
        }
        nx.pre = alloc<float>(kNextnRows * h);
        nx.post = alloc<float>(kNextnRows * h);
        nx.x = alloc<float>(h);
        nx.cat = alloc<float>(2U * h);
        nx.act = alloc<float>(std::size_t{c.top_k} * c.expert_ff);
        void* sp = nullptr;
        check(hipHostMalloc(&sp, kNextnRows * sizeof(Staging), hipHostMallocDefault), "next-token row staging");
        nx.stages = static_cast<Staging*>(sp);
        void* top_host = nullptr;
        check(hipHostMalloc(&top_host, kNextnRows * sizeof(std::uint32_t), hipHostMallocDefault), "next-token ids");
        nx.top = static_cast<std::uint32_t*>(top_host);
        std::fill(nx.top, nx.top + kNextnRows, 0U);
        if (vr.max >= 2U) {  // the rows form runs through the verify workspace (allocate_verify before this)
            nx.xr = alloc<float>(std::size_t{vr.max} * h);
            nx.catr = alloc<float>(std::size_t{vr.max} * 2U * h);
            void* wp = nullptr;
            check(hipHostMalloc(&wp, kNextnRows * 4U * sizeof(std::uint32_t), hipHostMallocDefault), "next-token position words");
            nx.words = static_cast<std::uint32_t*>(wp);
        }
        if (rmax) {
            nx.we = alloc<float>(std::size_t{rmax} * h);
            nx.wcat = alloc<float>(std::size_t{rmax} * 2U * h);
        }
    }

    // Both model drafters consume output_norm, including a DFly2-only pack.
    void allocate_prompt_hidden() {
        nx.ph = alloc<float>(std::size_t{rmax} * c.hidden);
        nx.pu = alloc<float>(std::size_t{rmax} * c.hidden);
        nx.mixh = alloc<hcc::MixRow<kHead>>(rmax);
        nx.partial = alloc<float>(hcc::mix_partial_floats<kHead>(rmax, c.hidden));
    }

    // Rows form of nextn_rows: rows off .. off + rows_n - 1 of the call (rows_n <= vr.max) through the verify rows form at
    // block L (attention_vrows / ffn_vrows: every non-expert weight read once for the chunk; BF16 experts and absorb heads
    // per row by the grouped dense rows). Per-row arithmetic = the per-row loop's (rows tile == single-row dense rows,
    // bitwise; the norms / rope / epilogues / flash / route are the same kernels over more rows).
    // kv_only: rows whose outputs the caller never reads stop after the block's caches (cache_vrows: the latent row and the
    // indexer keys depend only on the row's attn_norm input, so they are bitwise the full form's); their pre / post rows
    // are left as they were and their top is 0.
    void nextn_chunk_rows(const std::uint32_t* toks, const float* hid, std::uint32_t off, std::uint32_t rows_n, std::uint32_t p0,
                          bool kv_only) {
        const std::size_t h = c.hidden;
        vr.p0 = p0 + off;
        std::uint32_t* const words = nx.words + 4U * std::size_t{off};  // the rows' own pinned slots: no sync inside a call
        for (std::uint32_t r = 0; r < rows_n; ++r) {
            const auto pw = rows::position_words(vr.p0 + r, kIdxRatio);
            std::copy(pw.begin(), pw.end(), words + 4U * r);
        }
        check(hipMemcpyAsync(vr.dpos, words, 16U * std::size_t{rows_n}, hipMemcpyHostToDevice, s), "next-token position words upload");
        const auto& te = t("token_embd.weight");
        launch_hip_embedding_rows({te.p, te.type, c.hidden, c.vocab}, HipActivationStorage::fp32,
                                  std::span<const std::uint32_t>(toks + off, rows_n), nx.xr, c.hidden, s);
        splice_image_embeddings_range(slot_image(bound), toks + off, vr.p0 + 1U, rows_n, 1U, nx.xr);
        nextn_loaded_rows(rows_n, off, kv_only, [&](std::uint32_t r) { return hid + (off + r) * h; });
        std::fill(nx.top + off, nx.top + off + rows_n, 0U);
    }

    // Same MTP block for contiguous and independently addressed rows.
    template <class Hidden>
    void nextn_loaded_rows(std::uint32_t rows_n, std::uint32_t off, bool kv_only, Hidden&& hidden) {
        const std::uint32_t L = c.layers;
        const std::size_t h = c.hidden, nh = std::size_t{rows_n} * h;
        glu::launch_epilogue<glu::Round::bf16>(nx.xr, nullptr, nh, nh, nx.xr, s);  // e: BF16 values
        const float* const en = t(blk(L, "nextn.enorm.weight")).f();
        const float* const hn = t(blk(L, "nextn.hnorm.weight")).f();
        for (std::uint32_t r = 0; r < rows_n; ++r) {
            norm(nx.xr + r * h, en, c.hidden, c.rms_eps, nx.catr + 2U * r * h);
            norm(hidden(r), hn, c.hidden, c.rms_eps, nx.catr + 2U * r * h + h);
        }
        linear_vrows(blk(L, "nextn.eh_proj.weight"), nx.catr, 2U * c.hidden, c.hidden, rows_n, nx.xr);
        norm_rows(nx.xr, t(blk(L, "attn_norm.weight")).f(), c.hidden, rows_n, vr.xn);
        if (kv_only) {
            cache_vrows(L, rows_n);
            return;
        }
        // the drafter under TP (Forward::set_nextn_tp, both ranks in the draft rounds): this rank's heads / slots, joined
        if (tp.world == 2U) attention_vrows_tp(L, rows_n);
        else attention_vrows(L, rows_n);                                            // vr.xn -> vr.f (post_attention_norm)
        glu::launch_epilogue<glu::Round::bf16>(nx.xr, vr.f, nh, nh, nx.xr, s);    // x = bf(x + attn)
        norm_rows(nx.xr, t(blk(L, "ffn_norm.weight")).f(), c.hidden, rows_n, vr.xn);
        if (tp.world == 2U) ffn_vrows_tp(L, rows_n);
        else ffn_vrows(L, rows_n);                                                  // vr.xn -> vr.f (post_ffw_norm)
        glu::launch_epilogue<glu::Round::bf16>(nx.xr, vr.f, nh, nh, nx.xr, s);    // x = bf(x + ffn)
        check(hipMemcpyAsync(nx.pre + off * h, nx.xr, nh * 4U, hipMemcpyDeviceToDevice, s), "next-token hidden rows copy");
        norm_rows(nx.xr, t(blk(L, "nextn.shared_head_norm.weight")).f(), c.hidden, rows_n, nx.post + off * h);
    }

    [[nodiscard]] bool supports_mtp_round() const {
        return nx.on && nx.round_feed && !nx.row_loop && tp.world == 1U;
    }

    void mtp_slot_rows(std::span<const Forward::MtpSlotRow> input, bool post) {
        if (!supports_mtp_round() || !post || input.empty() || input.size() > std::min(vr.max, kNextnRows) ||
            vr.rows != 0U || !book.pending().empty())
            throw std::logic_error("hy4 HIP: invalid MTP round state");
        const auto count = static_cast<std::uint32_t>(input.size());
        const auto saved_slot = bound;
        const auto saved_p0 = vr.p0;
        const std::size_t h = c.hidden;
        vr.grp.clear();
        // Catch-up rows arrive as a contiguous interval per slot. Every depth
        // pass then contains one row for each of the slots still drafting.
        for (std::uint32_t r = 0; r < count; ++r) {
            const auto& row = input[r];
            if (row.slot >= book.slots() || row.pos >= context || !row.hidden ||
                (!row.dev_id && row.host_id >= c.vocab))
                throw std::invalid_argument("hy4 HIP: invalid MTP slot row");
            if (vr.grp.empty() || vr.grp.back().slot != row.slot) {
                if (std::ranges::any_of(vr.grp, [&](const auto& group) { return group.slot == row.slot; }))
                    throw std::invalid_argument("hy4 HIP: repeated MTP slot interval");
                vr.grp.push_back({row.slot, 1U, r, row.pos});
            } else {
                auto& group = vr.grp.back();
                if (row.pos != group.pos0 + group.rows)
                    throw std::invalid_argument("hy4 HIP: non-contiguous MTP slot interval");
                ++group.rows;
            }
        }
        const bool read_top = std::ranges::any_of(input, [](const auto& row) { return row.top_out != nullptr; });
        const bool read_hidden = std::ranges::any_of(input, [](const auto& row) { return row.hidden_out != nullptr; });
        const auto restore = [&] {
            vr.ng = 1U;
            vr.p0 = saved_p0;
            bind_slot(saved_slot);
        };
        try {
            vr.ng = static_cast<std::uint32_t>(vr.grp.size());
            vr.p0 = vr.grp.front().pos0;
            if (vr.ng == 1U) bind_slot(vr.grp.front().slot);
            auto* positions = vr.pos_host + 4U * vr.max;
            const auto& te = t("token_embd.weight");
            const HipEmbeddingTable table{te.p, te.type, c.hidden, c.vocab};
            for (std::uint32_t r = 0; r < count; ++r) {
                const auto& row = input[r];
                vr.rpos[r] = positions[r] = row.pos;
                const auto words = rows::position_words(row.pos, kIdxRatio);
                std::copy(words.begin(), words.end(), vr.pos_host + 4U * r);
                if (row.dev_id)
                    launch_hip_embedding_device_row(table, HipActivationStorage::fp32, row.dev_id, nx.xr + r * h, s);
                else {
                    launch_hip_embedding_rows(table, HipActivationStorage::fp32, std::span(&row.host_id, 1U),
                                              nx.xr + r * h, h, s);
                    splice_image_embeddings_range(slot_image(row.slot), &row.host_id, row.pos + 1U, 1U, 1U,
                                                  nx.xr + r * h);
                }
            }
            check(hipMemcpyAsync(vr.dpos, vr.pos_host, 16U * count, hipMemcpyHostToDevice, s), "MTP round positions");
            if (vr.ng > 1U)
                check(hipMemcpyAsync(vr.rpos_dev, positions, 4U * count, hipMemcpyHostToDevice, s), "MTP round positions");
            nextn_loaded_rows(count, 0U, !read_top && !read_hidden, [&](std::uint32_t r) { return input[r].hidden; });
            strix::HipMtpDraftHead* compact_head = nullptr;
            if (read_top) {
                if (nx.head == NextnHead::full) {
                    linear_vrows("output.weight", nx.post, c.hidden, c.vocab, count, vr.logits, false);
                    enqueue_vrows_greedy(count, nx.round_picks);
                    check(hipMemcpyAsync(vr.replies, nx.round_picks, count * sizeof(*nx.round_picks),
                                         hipMemcpyDeviceToHost, s), "MTP round result status");
                } else {
                    compact_head = &draft_head();
                    compact_head->begin_chain();
                }
            }
            std::uint32_t picked = 0;
            for (std::uint32_t r = 0; r < count; ++r) {
                if (input[r].hidden_out)
                    check(hipMemcpyAsync(input[r].hidden_out, nx.post + r * h, h * sizeof(float),
                                         hipMemcpyDeviceToDevice, s), "MTP round hidden");
                if (input[r].top_out) {
                    const auto* token = &nx.round_picks[r].token;
                    if (compact_head) {
                        compact_head->launch(nx.post + r * h, picked, s);
                        token = compact_head->device_token(picked++);
                    }
                    check(hipMemcpyAsync(input[r].top_out, token, sizeof(std::uint32_t),
                                         hipMemcpyDeviceToDevice, s), "MTP round pick");
                }
            }
            std::uint32_t bad = 0;
            check(hipMemcpyAsync(&bad, flag, sizeof(bad), hipMemcpyDeviceToHost, s), "MTP round status");
            // Position words reuse the target's pinned row staging. Complete
            // this pass before the next depth can replace those words.
            check(hipStreamSynchronize(s), "MTP round sync");
            if (bad) throw std::runtime_error("hy4 HIP: non-finite MTP round row");
            if (compact_head) (void)compact_head->read(picked);
            else if (read_top)
                for (std::uint32_t r = 0; r < count; ++r)
                    if (input[r].top_out && vr.replies[r].status != 0U)
                        throw std::runtime_error("hy4 HIP: non-finite MTP round pick");
        } catch (...) {
            (void)hipStreamSynchronize(s);
            restore();
            throw;
        }
        restore();
    }

    Forward::NextnOut nextn_rows(const std::uint32_t* toks, const float* hid, std::uint32_t R, std::uint32_t p0, bool want_top,
                                 std::uint32_t outputs) {
        if (!nx.on) throw std::logic_error("hy4 hip forward: nextn_rows needs ForwardOptions::nextn");
        if (R == 0U || R > kNextnRows) throw std::invalid_argument("hy4 hip forward: next-token rows outside 1 .. 32");
        if (want_top && outputs == 0U) throw std::invalid_argument("hy4 hip forward: want_top reads the last row's output");
        if (std::uint64_t{p0} + R > context) throw std::runtime_error("hy4 hip forward: next-token context full");
        for (std::uint32_t r = 0; r < R; ++r)
            if (toks[r] >= c.vocab) throw std::invalid_argument("hy4 hip forward: token outside the vocabulary");
        const std::uint32_t L = c.layers;
        const std::size_t h = c.hidden;
        const auto& te = t("token_embd.weight");
        const std::uint32_t saved = pos;  // attention / indexer read the query position from pos (the oracle's form)
        Staging* const saved_stage = stage;
        const std::uint32_t saved_p0 = vr.p0;  // the rows form binds the verify workspace (committed: vr.rows == 0)
        const auto pass = strix::spec::mtp_row_plan(R, outputs, !nx.row_loop && nx.words != nullptr && vr.rows == 0U);
        nx.logits_ready = false;
        nx.logits_full = false;
        std::uint32_t bad = 0;
        try {
            if (pass.use_rows) {  // KV-only prefix, then the rows whose hidden or top will be consumed
                const std::uint32_t kv_end = pass.kv_only;
                const auto width = std::min(vr.max, rows::kMaxVerifyRows);
                for (std::uint32_t off = 0, rows_n = 0; (rows_n = rows::nextn_chunk(off, kv_end, width)) != 0U; off += rows_n)
                    nextn_chunk_rows(toks, hid, off, rows_n, p0, true);
                for (std::uint32_t off = kv_end, rows_n = 0; (rows_n = rows::nextn_chunk(off, R, width)) != 0U; off += rows_n)
                    nextn_chunk_rows(toks, hid, off, rows_n, p0, false);
            }
            for (std::uint32_t r = 0; !pass.use_rows && r < R; ++r) {
                const std::uint32_t p = p0 + r;
                pos = p;
                hpos = {p, p / kIdxRatio * kIdxRatio, p / kIdxRatio, 0U};
                // the row's own pinned slot: no host sync between rows, so row r's queued uploads (position here, the
                // dense list length in attention) must not be overwritten by row r + 1; the call ends with a sync
                stage = nx.stages + r;
                stage->pos = hpos;
                check(hipMemcpyAsync(dpos, stage->pos.data(), sizeof hpos, hipMemcpyHostToDevice, s), "next-token position upload");
                const std::array<std::uint32_t, 1> one{toks[r]};
                launch_hip_embedding_rows({te.p, te.type, c.hidden, c.vocab}, HipActivationStorage::fp32, one, nx.x, c.hidden, s);
                glu::launch_epilogue<glu::Round::bf16>(nx.x, nullptr, h, h, nx.x, s);  // e: BF16 values
                splice_image_embeddings_range(slot_image(bound), &toks[r], p + 1U, 1U, 1U, nx.x);
                norm(nx.x, t(blk(L, "nextn.enorm.weight")).f(), c.hidden, c.rms_eps, nx.cat);
                norm(hid + r * h, t(blk(L, "nextn.hnorm.weight")).f(), c.hidden, c.rms_eps, nx.cat + h);
                linear(blk(L, "nextn.eh_proj.weight"), nx.cat, 2U * c.hidden, c.hidden, nx.x);
                norm(nx.x, t(blk(L, "attn_norm.weight")).f(), c.hidden, c.rms_eps, xn);
                attention(L);                                                       // xn -> f (post_attention_norm)
                glu::launch_epilogue<glu::Round::bf16>(nx.x, f, h, h, nx.x, s);    // x = bf(x + attn)
                norm(nx.x, t(blk(L, "ffn_norm.weight")).f(), c.hidden, c.rms_eps, xn);
                ffn(L);                                                             // xn -> f (post_ffw_norm)
                glu::launch_epilogue<glu::Round::bf16>(nx.x, f, h, h, nx.x, s);    // x = bf(x + ffn)
                check(hipMemcpyAsync(nx.pre + r * h, nx.x, h * 4U, hipMemcpyDeviceToDevice, s), "next-token hidden copy");
                norm(nx.x, t(blk(L, "nextn.shared_head_norm.weight")).f(), c.hidden, c.rms_eps, nx.post + r * h);
                nx.top[r] = 0U;
            }
            if (want_top) {  // the drafts' head on the last row: the BF16 head + device greedy, or the shared draft head
                nx.last_post = nx.post + (R - 1U) * h;
                if (nx.head == NextnHead::full) {
                    linear("output.weight", nx.last_post, c.hidden, c.vocab, logits_d, false);
                    const strix::ExecutionBufferAddress lg{{}, reinterpret_cast<std::uintptr_t>(logits_d), std::uint64_t{c.vocab} * 4U, 0U};
                    const strix::ExecutionBufferAddress pa{{}, reinterpret_cast<std::uintptr_t>(greedy_partials), greedy_bytes, 0U};
                    strix::enqueue_hip_greedy_rows(std::span<const strix::ExecutionBufferAddress>(&lg, 1U), c.vocab, pa, greedy_reply, s);
                    nx.logits_full = true;
                } else {
                    auto& dh = draft_head();
                    dh.begin_chain();
                    dh.launch(nx.last_post, 0U, s);
                }
            }
            check(hipMemcpyAsync(&bad, flag, 4, hipMemcpyDeviceToHost, s), "flag read");
            check(hipStreamSynchronize(s), "next-token sync");
        } catch (...) {
            pos = saved;
            stage = saved_stage;
            vr.p0 = saved_p0;
            throw;
        }
        pos = saved;
        stage = saved_stage;
        vr.p0 = saved_p0;
        if (bad) throw std::runtime_error("hy4 hip forward: non-finite value in a cache / operand row (next-token block)");
        if (want_top) {
            if (nx.head == NextnHead::full) {
                if (greedy_reply->status != 0U) throw std::runtime_error("hy4 hip forward: non-finite logit (next-token greedy status)");
                nx.top[R - 1U] = greedy_reply->token;
            } else {
                nx.top[R - 1U] = draft_head().read(1U)[0];  // throws on a non-finite selected row
            }
            nx.logits_ready = true;
        }
        return {nx.top, nx.pre, nx.post};
    }

    const std::vector<float>& nextn_logits() {
        if (!nx.logits_ready) throw std::logic_error("hy4 hip forward: nextn_logits without a want_top next-token call");
        if (!nx.logits_full) {  // the drafts used a q8 / q4 head: the full head's logits of the same row
            linear("output.weight", nx.last_post, c.hidden, c.vocab, logits_d, false);
            nx.logits_full = true;
        }
        nx.logits.resize(c.vocab);
        check(hipMemcpyAsync(nx.logits.data(), logits_d, nx.logits.size() * 4U, hipMemcpyDeviceToHost, s), "next-token logits read");
        check(hipStreamSynchronize(s), "next-token logits sync");
        return nx.logits;
    }

    // The shared MTP draft head over output.weight (reusing Q8_0 head_q8 directly with 0 extra bytes when q8 is selected,
    // or building compact Q4_0 directly from Q8_0/BF16 without requiring a duplicate BF16 output.weight).
    strix::HipMtpDraftHead& draft_head() {
        auto& slot = nx.head == NextnHead::q4 ? nx.q4 : nx.q8;
        if (!slot) {
            const auto& head = t("output.weight");
            const bool is_q8 = head.type == 8U;
            if ((!is_q8 && head.type != kTypeBf16) || head.dims.size() != 2U || head.dims[0] != c.hidden || head.dims[1] != c.vocab)
                throw std::runtime_error("hy4 hip forward: the q8 / q4 draft head needs BF16 or Q8_0 output.weight [vocab][hidden]");
            strix::HipMtpDraftHeadConfig cfg;
            cfg.hidden_size = c.hidden;
            cfg.vocab_size = c.vocab;
            cfg.max_depth = nx.round_feed ? std::min(vr.max, Forward::kMtpPassRows) : 1U;
            cfg.source = is_q8 ? strix::HipMtpDraftHeadSource::q8_0 : strix::HipMtpDraftHeadSource::bf16;
            cfg.q4 = nx.head == NextnHead::q4;
            cfg.full = is_q8 && !cfg.q4;  // reuse resident Q8_0 head directly (0 extra bytes)
            if (!cfg.full) {
                cfg.base_tokens.resize(c.vocab);
                for (std::uint32_t i = 0; i < c.vocab; ++i) cfg.base_tokens[i] = i;  // every row: ids identity
            }
            slot = std::make_unique<strix::HipMtpDraftHead>(head.p, std::move(cfg), static_cast<void*>(s));
        }
        return *slot;
    }

    // prefill(): the sink receives every prompt row's output_norm(hc_head collapse) (the MTP teacher input)
    void prompt_hidden_step() {  // after a whole-model step(): xn holds the head's input
        if (nx.sink) nx.sink(xn, pos - 1U, 1U);
    }
    // after prefill_window: pr.x0 holds the window's X rows. wide (the one-node prefill only): the window may write the
    // block's prompt K/V (set_prompt_kv); next = the id after the window's last row when the prompt holds it (the next
    // window's first id or a tail step's), else nullptr (the anchor, known after the prompt).
    void prompt_hidden_rows(std::uint32_t p0, std::uint32_t R, bool wide = false, const std::uint32_t* next = nullptr) {
        if (!nx.sink) return;
        if (!nx.ph) throw std::logic_error("hy4 hip forward: prompt hidden rows without the next-token workspace");
        hc_mix_collapse_norm<kHead>(pr.x0, t("output_hc_fn.weight").f(), t("output_hc_base.weight").f(),
                                    t("output_hc_scale.weight").f(), t("output_norm.weight").f(), R, nx.mixh,
                                    nx.partial, nx.pu, nx.ph, "prompt head site");
        nx.kv_written = 0;
        if (wide && nx.prompt_kv && nx.we && tp.world != 2U && !nx.tp) {
            const std::uint32_t n = next ? R : R - 1U;
            // whole index groups only, except the prompt's last window (its open group closes on the anchor's row)
            if (n != 0U && p0 % kIdxRatio == 0U && (n % kIdxRatio == 0U || next == nullptr)) {
                // A single final window leaves nx.ph and its successor ids
                // live until the caller finishes the prompt.
                if (nx.defer_prompt_kv && p0 == 0U && next == nullptr)
                    nx.deferred_prompt_kv_rows = n;
                else
                    nextn_prompt_kv(p0, n, next ? *next : 0U);
                nx.kv_written = n;
            }
        }
        struct Clear {
            std::uint32_t& v;
            ~Clear() { v = 0; }
        } clear{nx.kv_written};
        nx.sink(nx.ph, p0, R);
    }
    // The next-token block's K/V of prompt rows p0 .. p0 + n - 1 (input: nx.ph rows, successor ids from the prompt) in
    // the window's row GEMMs: the kv-only part of nextn_chunk_rows (e, h norms, eh_proj, attn_norm, latent row, indexer
    // token keys and the groups the rows close) over all n rows at once instead of verify-row chunks.
    void nextn_prompt_kv(std::uint32_t p0, std::uint32_t n, std::uint32_t next_id) {
        namespace dcr = strix::attn_core::cache_rows;
        namespace rp = strix::ops::rope;
        const std::uint32_t L = c.layers, kl = c.kv_lora, rope = c.qk_rope, row = kl + rope;
        const std::size_t h = c.hidden, nh = std::size_t{n} * h;
        const bool idx = indexed_of(L);
        std::vector<std::uint32_t> succ(n);
        for (std::uint32_t r = 0; r < n; ++r) {
            const std::size_t q = std::size_t{p0} + r + 1U;
            succ[r] = q < tokens.size() ? tokens[q] : next_id;
            if (succ[r] >= c.vocab) throw std::invalid_argument("hy4 hip forward: token outside the vocabulary");
        }
        const auto& te = t("token_embd.weight");
        launch_hip_embedding_rows({te.p, te.type, c.hidden, c.vocab}, HipActivationStorage::fp32, succ, nx.we, c.hidden, s);
        glu::launch_epilogue<glu::Round::bf16>(nx.we, nullptr, nh, nh, nx.we, s);  // e: BF16 values
        splice_image_embeddings_range(slot_image(bound), succ.data(), p0 + 1U, n, 1U, nx.we);
        norm_rows(nx.we, t(blk(L, "nextn.enorm.weight")).f(), c.hidden, n, nx.we);
        norm_rows(nx.ph, t(blk(L, "nextn.hnorm.weight")).f(), c.hidden, n, nx.pu);
        check(hipMemcpy2DAsync(nx.wcat, 2U * h * 4U, nx.we, h * 4U, h * 4U, n, hipMemcpyDeviceToDevice, s), "next-token prompt e rows");
        check(hipMemcpy2DAsync(nx.wcat + h, 2U * h * 4U, nx.pu, h * 4U, h * 4U, n, hipMemcpyDeviceToDevice, s), "next-token prompt h rows");
        linear_rows(blk(L, "nextn.eh_proj.weight"), nx.wcat, 2U * c.hidden, c.hidden, n, nx.we);
        norm_rows(nx.we, t(blk(L, "attn_norm.weight")).f(), c.hidden, n, pr.xn);
        linear_rows(blk(L, "attn_kv_a_mqa.weight"), pr.xn, c.hidden, row, n, pr.ckv);
        norm_rows_strided(pr.ckv, row, t(blk(L, "attn_kv_a_norm.weight")).f(), kl, n);
        const auto [cs, sn] = rope_tables_for_slot(bound, idx, p0, p0 + n);
        rp::launch<rp::Round::bf16>({pr.ckv, n, 1U, row, row, kl, rope / 2U, cs, sn, iota + p0, false}, s);
        check(dcr::store_rows({pr.ckv, row, iota + p0, 0U, n, latent_rows[L], latent[L], flag}, s), "next-token prompt latent rows store");
        if (idx) index_keys_rows(L, p0, n);
    }

    // ---- pair prime on a whole-model rank: layer-stage windows, then the state re-laid out (strix/pair/relayout.hpp) ----
    // Rows of `count` prompt positions from position 0 that the one-node prompt plan runs as windows (the rest: tail steps).
    [[nodiscard]] std::uint32_t window_rows(std::uint32_t count) const {
        if (rmax == 0U) return 0U;
        const auto plan = prompt_plan(0U, count, rmax);
        std::uint32_t n = 0;
        for (const auto& pw : plan.windows) n += pw.rows;
        if (plan.lead != 0U || n + plan.tail != count) throw std::logic_error("hy4 hip forward: prompt plan from position 0");
        return n;
    }
    void* range_seam() {
        if (!seam) {
            const std::size_t elems = std::size_t{rmax} * 4U * c.hidden;
            seam = seam_bf16 ? static_cast<void*>(alloc<std::uint16_t>(elems))
                             : static_cast<void*>(alloc<float>(elems));
        }
        return seam;
    }
    // Window [start, start + R) of layers [a, b) (one stage of a StageMap) with this rank's caches: the stage form's
    // prefill_window (embedding when a == 0, X rows in / out through `seam` otherwise, head on request when b == layers);
    // with b == layers the window's output_norm rows go to the prompt-hidden sink. One whole window of the one-node
    // prompt plan (no tail rows): the same windows as prefill(), the same bits. The first range of a window records its
    // ids; every later range of that window must carry the same ids. The position stays 0 until seat().
    const std::vector<float>& range_window(std::span<const std::uint32_t> win, std::uint32_t start, std::uint32_t a, std::uint32_t b,
                                           bool head, bool resident = false) {
        if (first != 0U || last != c.layers) throw std::logic_error("hy4 hip forward: range windows run on a whole-model rank");
        if (resident && a != 0U && (res_start != start || res_layer != a))
            throw std::logic_error("hy4 hip forward: a resident range continues its window's previous range");
        const bool prev_attn_ready = resident && a != 0U && res_attn_ready;
        const bool prev_engram_off = resident && a != 0U && res_engram_any_off;
        res_start = kNoResident;
        res_attn_ready = false;
        res_engram_any_off = false;
        if (rmax == 0U) throw std::runtime_error("hy4 hip forward: range windows need prompt rows");
        if (a >= b || b > c.layers || (head && b != c.layers)) throw std::invalid_argument("hy4 hip forward: range window layers");
        if (pos != 0U) throw std::logic_error("hy4 hip forward: range windows start a prompt (reset first)");
        const auto R = static_cast<std::uint32_t>(win.size());
        const auto plan = prompt_plan(start, R, rmax);
        if (plan.windows.size() != 1U || plan.tail != 0U || plan.windows.front().p0 != start || plan.windows.front().rows != R)
            throw std::logic_error("hy4 hip forward: a range window is one whole prompt window (no tail rows)");
        if (std::size_t{start} + R > context) throw std::runtime_error("hy4 hip forward: context full");
        if (tokens.size() == start) {
            for (const auto id : win) {
                if (id >= c.vocab) throw std::invalid_argument("hy4 hip forward: token outside the vocabulary");
                tokens.push_back(id);
            }
        } else if (tokens.size() >= std::size_t{start} + R) {
            for (std::uint32_t i = 0; i < R; ++i)
                if (tokens[start + i] != win[i]) throw std::logic_error("hy4 hip forward: range window ids differ from the window's");
        } else {
            throw std::logic_error("hy4 hip forward: range window out of prompt order");
        }
        if (!resident) (void)range_seam();
        else ring_io.ensure(c.layers);
        struct Restore {
            Impl& m;
            std::uint32_t f, l;
            ~Restore() {
                m.first = f;
                m.last = l;
                m.ring_io.record_kv_ready = false;
            }
        } restore{*this, first, last};
        // resident: the window's Engram rows of every layer queued once, at its first range (or earlier via prefetch_engram_window)
        if (resident && a == 0U) engram_submit(start, R, [this](std::uint32_t q) { return tokens[q]; });
        first = a;
        last = b;
        ring_io.record_kv_ready = resident;
        ring_io.last_kv_layer = kNoResident;
        times = {};
        prefill_window(start, R, head, resident, resident && b != c.layers, {}, prev_attn_ready, prev_engram_off);
        ring_io.record_kv_ready = false;
        first = restore.f;
        last = restore.l;
        if (b == c.layers) prompt_hidden_rows(start, R);  // pr.x0 holds the window's X rows after the last layer
        if (resident && b != c.layers) {
            res_start = start;
            res_layer = b;
        }
        return head ? logits : empty;
    }
    static constexpr std::uint32_t kNoResident = 0xFFFFFFFFU;
    std::uint32_t res_start = kNoResident, res_layer = 0;  // the resident window's start and its next layer
    bool res_attn_ready = false;       // carried hc_expand_mix_collapse_norm state across resident ring ranges
    bool res_engram_any_off = false;   // cached gate-off flag for current resident ring window
    struct RingIo {
        hipStream_t export_s = nullptr;
        std::vector<hipEvent_t> kv_ready;
        std::vector<hipEvent_t> kv_exported;
        std::vector<bool> kv_exported_valid;
        std::mutex ev_mu;
        std::vector<hipEvent_t> done_pool;
        std::mutex pinned_mu;
        std::vector<std::pair<std::byte*, std::size_t>> pinned_pool;
        std::unordered_map<std::byte*, std::size_t> pinned_sizes;
        bool record_kv_ready = false;
        std::uint32_t last_kv_layer = kNoResident;

        struct ExportTicket {
            RingIo* io = nullptr;
            hipEvent_t ev = nullptr;
            std::atomic<bool> done{false};
            ExportTicket(RingIo* r, hipEvent_t ev_in) noexcept : io(r), ev(ev_in) {}
            void wait() {
                if (!done.exchange(true, std::memory_order_acq_rel) && ev != nullptr) {
                    const hipError_t err = hipEventSynchronize(ev);
                    io->release_done_event(ev);
                    ev = nullptr;
                    if (err != hipSuccess) check(err, "ring export event sync");
                }
            }
            ~ExportTicket() {
                if (!done.exchange(true, std::memory_order_acq_rel) && ev != nullptr) {
                    (void)hipEventSynchronize(ev);
                    io->release_done_event(ev);
                    ev = nullptr;
                }
            }
        };

        void ensure(std::uint32_t layers) {
            if (!export_s) {
                int least_prio = 0, greatest_prio = 0;
                if (hipDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == hipSuccess && greatest_prio < least_prio)
                    check(hipStreamCreateWithPriority(&export_s, hipStreamNonBlocking, greatest_prio), "ring export stream (hi-prio)");
                else
                    check(hipStreamCreateWithFlags(&export_s, hipStreamNonBlocking), "ring export stream");
            }
            if (kv_ready.size() < layers) {
                const std::size_t prev = kv_ready.size();
                kv_ready.resize(layers, nullptr);
                kv_exported.resize(layers, nullptr);
                kv_exported_valid.resize(layers, false);
                for (std::size_t i = prev; i < layers; ++i) {
                    check(hipEventCreateWithFlags(&kv_ready[i], hipEventDisableTiming), "ring kv ready event");
                    check(hipEventCreateWithFlags(&kv_exported[i], hipEventDisableTiming), "ring kv exported event");
                }
            }
        }
        hipEvent_t acquire_done_event() {
            {
                std::lock_guard<std::mutex> lock(ev_mu);
                if (!done_pool.empty()) {
                    hipEvent_t ev = done_pool.back();
                    done_pool.pop_back();
                    return ev;
                }
            }
            hipEvent_t ev = nullptr;
            check(hipEventCreateWithFlags(&ev, hipEventDisableTiming), "ring export done event");
            return ev;
        }
        void release_done_event(hipEvent_t ev) noexcept {
            if (!ev) return;
            std::lock_guard<std::mutex> lock(ev_mu);
            done_pool.push_back(ev);
        }
        std::byte* alloc_pinned(std::size_t bytes) {
            if (bytes == 0U) return nullptr;
            {
                std::lock_guard<std::mutex> lock(pinned_mu);
                std::size_t best = pinned_pool.size();
                for (std::size_t i = 0; i < pinned_pool.size(); ++i) {
                    if (pinned_pool[i].second >= bytes &&
                        (best == pinned_pool.size() || pinned_pool[i].second < pinned_pool[best].second))
                        best = i;
                }
                if (best != pinned_pool.size()) {
                    std::byte* ptr = pinned_pool[best].first;
                    if (best + 1U != pinned_pool.size()) pinned_pool[best] = pinned_pool.back();
                    pinned_pool.pop_back();
                    return ptr;
                }
            }
            void* p = nullptr;
            check(hipHostMalloc(&p, bytes, hipHostMallocDefault), "ring pinned slab alloc");
            auto* bp = static_cast<std::byte*>(p);
            std::lock_guard<std::mutex> lock(pinned_mu);
            pinned_sizes[bp] = bytes;
            return bp;
        }
        void free_pinned(std::byte* ptr) noexcept {
            if (!ptr) return;
            bool do_free = false;
            {
                std::lock_guard<std::mutex> lock(pinned_mu);
                const auto it = pinned_sizes.find(ptr);
                if (it != pinned_sizes.end()) {
                    if (pinned_pool.size() < 40U) {
                        pinned_pool.emplace_back(ptr, it->second);
                    } else {
                        pinned_sizes.erase(it);
                        do_free = true;
                    }
                } else {
                    do_free = true;
                }
            }
            if (do_free) (void)hipHostFree(ptr);
        }
        void sync_streams() {
            if (export_s) check(hipStreamSynchronize(export_s), "ring export stream sync");
        }
        void reset_exported() noexcept {
            if (export_s) (void)hipStreamSynchronize(export_s);
            std::fill(kv_exported_valid.begin(), kv_exported_valid.end(), false);
            record_kv_ready = false;
            last_kv_layer = kNoResident;
        }
        void destroy() noexcept {
            if (export_s) (void)hipStreamSynchronize(export_s);
            {
                std::lock_guard<std::mutex> lock(ev_mu);
                for (hipEvent_t ev : done_pool)
                    if (ev) (void)hipEventDestroy(ev);
                done_pool.clear();
            }
            for (hipEvent_t ev : kv_ready)
                if (ev) (void)hipEventDestroy(ev);
            kv_ready.clear();
            for (hipEvent_t ev : kv_exported)
                if (ev) (void)hipEventDestroy(ev);
            kv_exported.clear();
            kv_exported_valid.clear();
            if (export_s) { (void)hipStreamDestroy(export_s); export_s = nullptr; }
            {
                std::lock_guard<std::mutex> lock(pinned_mu);
                for (const auto& [ptr, sz] : pinned_pool) {
                    (void)sz;
                    if (ptr) (void)hipHostFree(ptr);
                }
                pinned_pool.clear();
                pinned_sizes.clear();
            }
        }
    } ring_io;
    void record_prompt(std::span<const std::uint32_t> prompt_ids) {
        if (first != 0U || last != c.layers) throw std::logic_error("hy4 hip forward: record_prompt on a whole-model rank");
        if (pos != 0U || !tokens.empty()) throw std::logic_error("hy4 hip forward: record_prompt starts a prompt (reset first)");
        if (prompt_ids.size() > context) throw std::runtime_error("hy4 hip forward: context full");
        for (const auto id : prompt_ids)
            if (id >= c.vocab) throw std::invalid_argument("hy4 hip forward: token outside the vocabulary");
        tokens.assign(prompt_ids.begin(), prompt_ids.end());
    }
    void prefetch_engram_window(std::uint32_t start, std::uint32_t rows) {
        if (first != 0U || last != c.layers) throw std::logic_error("hy4 hip forward: prefetch_engram_window on a whole-model rank");
        if (std::size_t{start} + rows > tokens.size())
            throw std::invalid_argument("hy4 hip forward: prefetch_engram_window requires recorded prompt tokens");
        engram_submit(start, rows, [this](std::uint32_t q) { return tokens[q]; });
    }
    std::function<void()> export_rows_async(std::uint32_t l, std::uint32_t p0, std::uint32_t p1, std::span<std::byte> out) {
        if (rows_bytes(l, p0, p1) != out.size())
            throw std::invalid_argument("hy4 hip forward: cache rows bytes of layer " + std::to_string(l));
        if (out.empty()) return {};
        ring_io.ensure(c.layers);
        if (std::exchange(ring_io.last_kv_layer, kNoResident) != l)
            check(hipEventRecord(ring_io.kv_ready[l], s), "ring kv fallback record");
        check(hipStreamWaitEvent(ring_io.export_s, ring_io.kv_ready[l], 0), "ring export wait kv");
        std::size_t at = 0;
        for (const auto& piece : row_pieces(l, p0, p1)) {
            if (piece.base == nullptr) continue;
            const auto sp = cr::slot_spans(piece.rows, piece.p0, piece.p1);
            for (unsigned i = 0; i < sp.count; ++i) {
                std::uint16_t* dev = piece.base + static_cast<std::size_t>(sp.span[i].slot) * piece.rows.width;
                const auto n = static_cast<std::size_t>(sp.span[i].rows) * piece.rows.width * sizeof(std::uint16_t);
                check(hipMemcpyAsync(out.data() + at, dev, n, hipMemcpyDeviceToHost, ring_io.export_s), "ring cache rows export async");
                at += n;
            }
        }
        check(hipEventRecord(ring_io.kv_exported[l], ring_io.export_s), "ring kv exported record");
        ring_io.kv_exported_valid[l] = true;
        hipEvent_t done_ev = ring_io.acquire_done_event();
        check(hipEventRecord(done_ev, ring_io.export_s), "ring export done record");
        auto ticket = std::make_shared<RingIo::ExportTicket>(&ring_io, done_ev);
        return [ticket = std::move(ticket)]() { ticket->wait(); };
    }
    std::function<void()> import_rows_async(std::uint32_t l, std::uint32_t p0, std::uint32_t p1, std::span<const std::byte> in) {
        if (rows_bytes(l, p0, p1) != in.size())
            throw std::invalid_argument("hy4 hip forward: cache rows bytes of layer " + std::to_string(l));
        if (in.empty()) return {};
        ring_io.last_kv_layer = kNoResident;
        ring_io.ensure(c.layers);
        if (ring_io.kv_exported_valid[l])
            check(hipStreamWaitEvent(s, ring_io.kv_exported[l], 0), "ring import wait prior export");
        std::size_t at = 0;
        for (const auto& piece : row_pieces(l, p0, p1)) {
            if (piece.base == nullptr) continue;
            const auto sp = cr::slot_spans(piece.rows, piece.p0, piece.p1);
            for (unsigned i = 0; i < sp.count; ++i) {
                std::uint16_t* dev = piece.base + static_cast<std::size_t>(sp.span[i].slot) * piece.rows.width;
                const auto n = static_cast<std::size_t>(sp.span[i].rows) * piece.rows.width * sizeof(std::uint16_t);
                check(hipMemcpyAsync(dev, in.data() + at, n, hipMemcpyHostToDevice, s), "ring cache rows import async");
                at += n;
            }
        }
        hipEvent_t done_ev = ring_io.acquire_done_event();
        check(hipEventRecord(done_ev, s), "ring import done record");
        auto ticket = std::make_shared<RingIo::ExportTicket>(&ring_io, done_ev);
        return [ticket = std::move(ticket)]() { ticket->wait(); };
    }
    // The window ring's message pieces of layer l for positions [p0, p1): {base, rows layout, first row, end row} in the
    // position space of each piece (group keys: groups of index_ratio positions).
    struct RowPiece {
        std::uint16_t* base;
        cr::Rows rows;
        std::uint64_t p0, p1;
    };
    [[nodiscard]] std::array<RowPiece, 3> row_pieces(std::uint32_t l, std::uint32_t p0, std::uint32_t p1) const {
        if (first != 0U || last != c.layers || l >= c.layers) throw std::logic_error("hy4 hip forward: cache rows on a whole-model rank");
        if (p0 > p1 || p1 > context) throw std::invalid_argument("hy4 hip forward: cache rows beyond the context");
        const auto lc = layer_caches(c, l, context, rows::cache_rows(rmax, vr.max));
        std::array<RowPiece, 3> pieces{};
        pieces[0] = {latent[l], latent_rows[l], p0, p1};
        if (c.indexed[l] != 0U) {
            if (p0 % c.index_ratio != 0U || p1 % c.index_ratio != 0U)
                throw std::invalid_argument("hy4 hip forward: cache rows of an indexed layer start and end on a group");
            pieces[1] = {tkeys[l], tk_rows[l], p0, p1};
            pieces[2] = {gkeys[l], lc.group_keys, p0 / c.index_ratio, p1 / c.index_ratio};
        }
        return pieces;
    }
    std::uint64_t rows_bytes(std::uint32_t l, std::uint32_t p0, std::uint32_t p1) const {
        std::uint64_t n = 0;
        for (const auto& piece : row_pieces(l, p0, p1)) {
            if (piece.base == nullptr) continue;
            const auto sp = cr::slot_spans(piece.rows, piece.p0, piece.p1);
            for (unsigned i = 0; i < sp.count; ++i) n += sp.span[i].rows * piece.rows.width * sizeof(std::uint16_t);
        }
        return n;
    }
    void rows_copy(std::uint32_t l, std::uint32_t p0, std::uint32_t p1, std::byte* host, std::size_t bytes, bool out) {
        if (rows_bytes(l, p0, p1) != bytes) throw std::invalid_argument("hy4 hip forward: cache rows bytes of layer " + std::to_string(l));
        ring_io.last_kv_layer = kNoResident;
        std::size_t at = 0;
        for (const auto& piece : row_pieces(l, p0, p1)) {
            if (piece.base == nullptr) continue;
            const auto sp = cr::slot_spans(piece.rows, piece.p0, piece.p1);
            for (unsigned i = 0; i < sp.count; ++i) {
                std::uint16_t* dev = piece.base + static_cast<std::size_t>(sp.span[i].slot) * piece.rows.width;
                const auto n = static_cast<std::size_t>(sp.span[i].rows) * piece.rows.width * sizeof(std::uint16_t);
                if (out) check(hipMemcpyAsync(host + at, dev, n, hipMemcpyDeviceToHost, s), "cache rows export");
                else check(hipMemcpyAsync(dev, host + at, n, hipMemcpyHostToDevice, s), "cache rows import");
                at += n;
            }
        }
        check(hipStreamSynchronize(s), out ? "cache rows export sync" : "cache rows import sync");
    }
    // After every window's ranges ran here or were imported: the position after them (tail steps / decode follow).
    void seat(std::uint32_t positions) {
        if (first != 0U || last != c.layers) throw std::logic_error("hy4 hip forward: seat on a whole-model rank");
        if (tokens.size() != positions || pos != 0U) throw std::logic_error("hy4 hip forward: seat position differs from the ids recorded");
        engram_release_all();
        if (df.on && df.sparse && !df.history.empty())
            std::fill(df.history[bound].selected.begin(), df.history[bound].selected.end(), ~0U);
        pos = positions;
    }
    // Per-layer state of `positions` prompt rows (hy4_hip_plan layer_caches): the latent rows (by position, or the ring's
    // first min(P, ring) slots = every written slot), the indexer's token-key ring and group keys of indexed layers.
    struct CachePiece {
        std::uint16_t* base;
        std::size_t elements;
    };
    [[nodiscard]] std::array<CachePiece, 3> cache_pieces(std::uint32_t l, std::uint32_t positions, bool sealed = false) const {
        if (l < first || l >= last) throw std::logic_error("hy4 hip forward: cache pieces outside the layer stage");
        if (positions > context) throw std::invalid_argument("hy4 hip forward: cache positions beyond the context");
        const auto lc = layer_caches(c, l, context, rows::cache_rows(rmax, vr.max));
        const auto rows_of = [positions](std::uint64_t n) { return static_cast<std::size_t>(std::min<std::uint64_t>(positions, n)); };
        const std::uint64_t lat_cap = latent_rows[l].ring == 0U ? std::uint64_t{context} : std::uint64_t{latent_rows[l].ring};
        std::array<CachePiece, 3> pieces{};
        pieces[0] = {latent[l], rows_of(lat_cap) * latent_rows[l].width};
        if (c.indexed[l] != 0U) {
            pieces[1] = {tkeys[l], rows_of(tk_rows[l].ring) * tk_rows[l].width};
            const std::uint64_t groups = (std::uint64_t{positions} + (sealed ? 0U : c.index_ratio - 1U)) / c.index_ratio;
            pieces[2] = {gkeys[l], static_cast<std::size_t>(std::min<std::uint64_t>(groups, lc.group_rows)) * lc.group_keys.width};
        }
        return pieces;
    }
    [[nodiscard]] std::array<CachePiece, 3> nextn_cache_pieces(std::uint32_t positions, bool sealed = false) const {
        if (!nx.on) return {};
        if (positions > context) throw std::invalid_argument("hy4 hip forward: cache positions beyond the context");
        const std::uint32_t L = c.layers;
        Config cx = c;
        cx.heads.push_back(c.nextn_heads);
        cx.indexed.push_back(c.nextn_indexed);
        cx.dense.push_back(0U);
        const auto lc = layer_caches(cx, L, context, rows::cache_rows(rmax, vr.max));
        const auto rows_of = [positions](std::uint64_t n) { return static_cast<std::size_t>(std::min<std::uint64_t>(positions, n)); };
        const std::uint64_t lat_cap = latent_rows[L].ring == 0U ? std::uint64_t{context} : std::uint64_t{latent_rows[L].ring};
        std::array<CachePiece, 3> pieces{};
        pieces[0] = {latent[L], rows_of(lat_cap) * latent_rows[L].width};
        if (c.nextn_indexed != 0U) {
            pieces[1] = {tkeys[L], rows_of(tk_rows[L].ring) * tk_rows[L].width};
            const std::uint64_t groups = (std::uint64_t{positions} + (sealed ? 0U : c.index_ratio - 1U)) / c.index_ratio;
            pieces[2] = {gkeys[L], static_cast<std::size_t>(std::min<std::uint64_t>(groups, lc.group_rows)) * lc.group_keys.width};
        }
        return pieces;
    }
    template <class Copy>
    void slot_state_pieces(std::uint32_t positions, Copy&& copy) const {
        if (positions > context)
            throw std::invalid_argument("hy4 slot state requires a frontier within context");
        for (std::uint32_t l = first; l < last; ++l)
            for (const auto& region : cache_pieces(l, positions, true))
                if (region.elements != 0U) copy(region.base, region.elements * sizeof(std::uint16_t));
        if (nx.on)
            for (const auto& region : nextn_cache_pieces(positions, true))
                if (region.elements != 0U) copy(region.base, region.elements * sizeof(std::uint16_t));
    }

    void cache_copy(std::uint32_t l, std::uint32_t positions, std::byte* host, std::size_t bytes, bool out) {
        std::size_t at = 0;
        for (const auto& piece : cache_pieces(l, positions)) {
            if (piece.elements == 0U) continue;
            const std::size_t n = piece.elements * sizeof(std::uint16_t);
            if (at + n > bytes) throw std::invalid_argument("hy4 hip forward: cache bytes of layer " + std::to_string(l));
            if (out) check(hipMemcpyAsync(host + at, piece.base, n, hipMemcpyDeviceToHost, s), "cache export");
            else check(hipMemcpyAsync(piece.base, host + at, n, hipMemcpyHostToDevice, s), "cache import");
            at += n;
        }
        if (at != bytes) throw std::invalid_argument("hy4 hip forward: cache bytes of layer " + std::to_string(l));
        check(hipStreamSynchronize(s), out ? "cache export sync" : "cache import sync");
    }

#include "hy4/hip/hy4_hip_rows.inc"  // verify rows (hy4_rows): forward_rows / commit_rows over the step's helpers
#include "hy4/hip/hy4_hip_dfly.inc"  // DFly2 block drafter: draft layers as target DSA blocks over the shared latent caches

    // Declared after vr / engram_windows / engram_reader so teardown stops the worker before buffers & reader die.
    std::optional<strix::exec::HipHostReady> engram_ready;
    strix::engram::StepPrefetch engram_prefetch;

    [[nodiscard]] bool dfly_state_has_selection(std::uint32_t positions) const noexcept {
        return df.on && df.selection_slots != 0U && positions != 0U && !gi::dense(preset::indexer, positions - 1U);
    }
    [[nodiscard]] std::size_t dfly_state_bytes(std::uint32_t positions) const noexcept {
        if (!df.on) return 0U;
        std::size_t bytes = sizeof(std::uint32_t) + std::size_t{c.hidden} * sizeof(float);
        if (dfly_state_has_selection(positions))
            bytes += std::size_t{df.layers} *
                     (sizeof(std::uint32_t) + std::size_t{kIndexListStride} * sizeof(std::uint32_t) + sizeof(std::uint32_t));
        return bytes;
    }
    void validate_dfly_state(std::uint32_t positions, const std::byte* in) const {
        if (!df.on) return;
        std::uint32_t pred = ~0U;
        std::memcpy(&pred, in, sizeof(pred));
        if (pred != ~0U && pred >= positions)
            throw std::invalid_argument("invalid DFly2 predecessor in Hy4 slot state");
        in += sizeof(pred) + std::size_t{c.hidden} * sizeof(float);
        if (dfly_state_has_selection(positions)) {
            const std::size_t entry_tail = std::size_t{kIndexListStride} * sizeof(std::uint32_t) + sizeof(std::uint32_t);
            for (std::uint32_t i = 0; i < df.layers; ++i) {
                std::uint32_t sel = ~0U;
                std::memcpy(&sel, in, sizeof(sel));
                if (sel != ~0U && sel >= positions)
                    throw std::invalid_argument("invalid DFly2 selection in Hy4 slot state");
                in += sizeof(sel) + entry_tail;
            }
        }
    }
    void export_dfly_state(std::uint32_t positions, std::byte*& out) const {
        if (!df.on) return;
        const auto& history = df.history[bound];
        std::memcpy(out, &history.predecessor, sizeof(history.predecessor));
        out += sizeof(history.predecessor);
        const std::size_t hbytes = std::size_t{c.hidden} * sizeof(float);
        check(hipMemcpyAsync(out, history.hidden, hbytes, hipMemcpyDeviceToHost, s), "Hy4 dfly hidden export");
        out += hbytes;
        if (dfly_state_has_selection(positions)) {
            const std::uint32_t slot = (positions - 1U) % df.selection_slots;
            const std::size_t lbytes = std::size_t{kIndexListStride} * sizeof(std::uint32_t);
            for (std::uint32_t i = 0; i < df.layers; ++i) {
                const std::size_t row = std::size_t{i} * df.selection_slots + slot;
                const std::uint32_t sel = history.selected[row];
                std::memcpy(out, &sel, sizeof(sel));
                out += sizeof(sel);
                check(hipMemcpyAsync(out, history.lists + row * kIndexListStride, lbytes, hipMemcpyDeviceToHost, s),
                      "Hy4 dfly list export");
                out += lbytes;
                check(hipMemcpyAsync(out, history.counts + row, sizeof(std::uint32_t), hipMemcpyDeviceToHost, s),
                      "Hy4 dfly count export");
                out += sizeof(std::uint32_t);
            }
        }
    }
    void import_dfly_state(std::uint32_t positions, const std::byte*& in) {
        if (!df.on) return;
        auto& history = df.history[bound];
        std::uint32_t pred = ~0U;
        std::memcpy(&pred, in, sizeof(pred));
        in += sizeof(pred);
        const std::size_t hbytes = std::size_t{c.hidden} * sizeof(float);
        check(hipMemcpyAsync(history.hidden, in, hbytes, hipMemcpyHostToDevice, s), "Hy4 dfly hidden restore");
        in += hbytes;
        history.predecessor = pred;
        if (dfly_state_has_selection(positions)) {
            const std::uint32_t slot = (positions - 1U) % df.selection_slots;
            const std::size_t lbytes = std::size_t{kIndexListStride} * sizeof(std::uint32_t);
            for (std::uint32_t i = 0; i < df.layers; ++i) {
                const std::size_t row = std::size_t{i} * df.selection_slots + slot;
                std::uint32_t sel = ~0U;
                std::memcpy(&sel, in, sizeof(sel));
                in += sizeof(sel);
                check(hipMemcpyAsync(history.lists + row * kIndexListStride, in, lbytes, hipMemcpyHostToDevice, s),
                      "Hy4 dfly list restore");
                in += lbytes;
                check(hipMemcpyAsync(history.counts + row, in, sizeof(std::uint32_t), hipMemcpyHostToDevice, s),
                      "Hy4 dfly count restore");
                in += sizeof(std::uint32_t);
                history.selected[row] = sel;
            }
        }
    }

    ~Impl() {
        engram_prefetch.stop();
        ring_io.destroy();
        if (s) {
            (void)hipStreamSynchronize(s);
            if (vrows_graphs) {
                const auto& graphs = *vrows_graphs;
                std::fprintf(stderr, "hy4 width graphs: captures=%u launches=%llu\n", graphs.instantiations(),
                             static_cast<unsigned long long>(graphs.runs()));
                vrows_graphs.reset();
            }
            if (df.graphs) {
                const auto& graphs = *df.graphs;
                if (graphs.runs() != 0U || graphs.instantiations() != 0U)
                    std::fprintf(stderr, "hy4 dfly graphs: captures=%u launches=%llu\n",
                                 graphs.instantiations(), static_cast<unsigned long long>(graphs.runs()));
                df.graphs.reset();
            }
            for (const auto& [src, copy] : df.iu4_copies)
                strix::q6p::iu4::unregister_tensor(src, static_cast<const unsigned char*>(copy.get()));
            df.iu4_copies.clear();
            for (const auto& [src, copy] : df.q6_copies) {
                strix::q6p::unregister_tensor(src, static_cast<const unsigned char*>(copy));
                static_cast<void>(hipFree(copy));
            }
            df.q6_copies.clear();
            screened_head.reset();
            nx.q8.reset();  // the draft heads synchronise their stream (s) on destruction
            nx.q4.reset();
            slot_images.clear();
            mrope.free_all();
            q6.clear();
            iu4.clear();
            mem.clear();
            (void)hipStreamDestroy(s);
            s = nullptr;
        } else {
            for (const auto& [src, copy] : df.iu4_copies)
                strix::q6p::iu4::unregister_tensor(src, static_cast<const unsigned char*>(copy.get()));
            df.iu4_copies.clear();
            for (const auto& [src, copy] : df.q6_copies) {
                strix::q6p::unregister_tensor(src, static_cast<const unsigned char*>(copy));
                static_cast<void>(hipFree(copy));
            }
            df.q6_copies.clear();
            mrope.free_all();
            q6.clear();
            iu4.clear();
            mem.clear();
        }
        engram_ready.reset();
        if (greedy_reply) { (void)hipHostFree(greedy_reply); greedy_reply = nullptr; }
        if (stage) { (void)hipHostFree(stage); stage = nullptr; }
        if (engram_stage) { (void)hipHostFree(engram_stage); engram_stage = nullptr; }
        if (pr.gate_off_host) { (void)hipHostFree(pr.gate_off_host); pr.gate_off_host = nullptr; }
        if (pr.flag_host) { (void)hipHostFree(pr.flag_host); pr.flag_host = nullptr; }
        if (pr.layer_fault_host) { (void)hipHostFree(pr.layer_fault_host); pr.layer_fault_host = nullptr; }
        if (nx.top) { (void)hipHostFree(nx.top); nx.top = nullptr; }
        if (nx.stages) { (void)hipHostFree(nx.stages); nx.stages = nullptr; }
        if (nx.words) { (void)hipHostFree(nx.words); nx.words = nullptr; }
    }
};

Forward::Forward(const ForwardOptions& o) : impl_(std::make_unique<Impl>()) {
    if (o.parts.empty()) throw std::invalid_argument("hy4 hip forward: no pack parts");
    const auto source = strix::hy4::open_hy4_tensor_source(o.parts);
    const auto& full = source->config();
    impl_->c = o.depth == 0U ? full : full.truncated(o.depth);
    if (!impl_->c.engram_layers.empty()) impl_->engram_hash.emplace(impl_->c);
    impl_->first = o.first;
    impl_->last = o.last == 0U ? impl_->c.layers : o.last;
    impl_->context = o.context;
    impl_->rmax = o.prompt_rows;
    impl_->prompt_window_band = o.prompt_window_band;
    if (impl_->first >= impl_->last || impl_->last > impl_->c.layers || o.context == 0U)
        throw std::invalid_argument("hy4 hip forward: layer range / context");
    if (o.prompt_rows != 0U && !prompt_window_ok(o.prompt_rows))
        throw std::invalid_argument("hy4 hip forward: prompt rows must be a multiple of 8, at least 16");
    const auto verify_limit = o.wide_cohort
        ? rows::serve_verify_rows(rows::kMaxServeSlots) : rows::kMaxVerifyRows;
    if (o.verify_rows > verify_limit) throw std::invalid_argument("hy4 hip forward: verify rows exceed the arena");
    impl_->vr.max = o.verify_rows;
    impl_->head_q8_on = o.head_q8;
    impl_->screened_head_on = strix::envcfg::strict_flag("STRIX_HY4_SCREENED_LM_HEAD", true);
    impl_->verify_screened_head_on = strix::envcfg::strict_flag("STRIX_HY4_HIP_VERIFY_SCREENED_HEAD", false);
    impl_->rot_binding = o.rot_lut;
    impl_->iu4_set = o.decode_iu4;
    impl_->pf_expert_a8 = o.prefill_expert_a8;
    impl_->pf_w4a4 = o.prefill_moe_w4a4;
    impl_->prompt_q8_f16 = o.prompt_q8_f16;
    impl_->pf_router_wmma = o.pf_router_wmma;
    impl_->q6_set = o.decode_q6;
    impl_->nx.on = o.nextn;  // before load(): wanted() admits the next-token block
    impl_->nx.head = o.nextn_head;
    if (o.nextn && (impl_->first != 0U || impl_->last != impl_->c.layers || impl_->c.nextn != 1U))
        throw std::invalid_argument("hy4 hip forward: the next-token block needs a whole-model rank of a pack that carries it");
    check(hipStreamCreateWithFlags(&impl_->s, hipStreamNonBlocking), "stream");
    impl_->load(*source, o.tp_ep2_rank);
    impl_->compact_nextn_experts();
    impl_->allocate();
    impl_->build_rot_lut();
    impl_->build_head_q8();
    impl_->build_iu4();
    impl_->build_q6();
    impl_->build_screened_head();
    // Native int4_g128 grouped prefill (form 71: down_prefill_wmma_int4_g128<Compact=true> + enqueue_combine_compact_bf16)
    // is bit-exact against FP32 rawdots (pf_store_epilogue=1), +3.1% to +3.5% faster on gfx1151 (1K: 574.0 -> 592.4 tok/s,
    // 2K: 631.4 -> 650.8 tok/s with pf_mha=1), and halves rawdots UMA. Default ON for all-int4_g128 checkpoints unless
    // STRIX_HY4_MOE_ROUTE_BF16=0 rolls it back.
    const bool compact_dots_int4 = impl_->has_int4_g128_experts() &&
        strix::envcfg::flag("STRIX_HY4_MOE_ROUTE_BF16", true);
    const bool compact_dots = (o.moe_route_bf16 || compact_dots_int4) && !impl_->int4_g128_fp32_ref;
    if (impl_->rmax) {
        impl_->allocate_prompt(compact_dots);
        if (compact_dots && compact_dots_int4 && !o.moe_route_bf16) {
            impl_->report.queue_line +=
                "prompt moe_route_bf16=1 (int4_g128 bit-exact default; STRIX_HY4_MOE_ROUTE_BF16=0 to disable)\n";
        }
    }
    if (impl_->rmax) impl_->build_router_wmma();
    if (impl_->rmax && impl_->pf_w4a4) impl_->build_w4a4();
    if (impl_->rmax && impl_->pf_w4a4_int4) impl_->build_w4a4_int4();
    if (impl_->vr.max) impl_->allocate_verify();
    if (impl_->rmax && (impl_->nx.on || !o.dfly.empty() || o.prompt_hidden)) impl_->allocate_prompt_hidden();
    if (impl_->nx.on) impl_->allocate_nextn(o.wide_cohort);
    if (!o.dfly.empty()) impl_->allocate_dfly(o.dfly, o.dfly_format);
}
void Forward::forward_rows(std::span<const std::uint32_t> tokens, bool logits, bool device_logits, bool skip_head) {
    impl_->ensure_engram_reader();
    impl_->forward_rows(tokens, logits, device_logits, skip_head);
}
const float* Forward::rows_logits_device() const noexcept { return impl_->vr.logits; }
bool Forward::sample_verify_rows(std::uint32_t row, TokenSampler& sampler, std::uint64_t first,
                                 std::span<std::uint32_t> ids) {
    if (!device_token_sampling_enabled(sampler.policy())) return false;
    const auto& vr = impl_->vr;
    if (!vr.logits_full)
        throw std::logic_error("hy4 hip forward: sample_verify_rows requires full device logits");
    if (!has_head() || ids.empty() || row >= vr.rows || ids.size() > vr.rows - row ||
        ids.size() > device_sample_max_rows)
        throw std::invalid_argument("invalid Hy4 sample rows");
    const auto vocab = impl_->c.vocab;
    if (!impl_->token_sampler)
        impl_->token_sampler = std::make_unique<HipTokenSamplerDevice>(vocab, std::min(vr.max, device_sample_max_rows));
    std::array<DeviceSampleRow, device_sample_max_rows> rows{};
    for (std::size_t i = 0; i < ids.size(); ++i)
        rows[i] = {{{}, reinterpret_cast<std::uintptr_t>(vr.logits + (row + i) * vocab),
                    std::uint64_t{vocab} * sizeof(float), 0U}, first + i};
    const auto decided = impl_->token_sampler->decide(sampler, std::span(rows).first(ids.size()), impl_->s);
    for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = decided[i].token;
    return true;
}
std::uint32_t Forward::max_positions() const noexcept { return impl_->context; }
void Forward::configure_slots(std::uint32_t n, std::uint32_t prefill_cap) {
    impl_->configure_slots(n, prefill_cap);
    impl_->ensure_engram_reader();
}
std::uint32_t Forward::slot_count() const noexcept { return static_cast<std::uint32_t>(impl_->seqs.size()); }
std::uint64_t Forward::slot_bytes() const noexcept { return impl_->slot_cache_bytes; }
std::uint32_t Forward::slot_committed(std::uint32_t slot) const { return impl_->book.committed(slot); }
void Forward::reset_slot(std::uint32_t slot) { impl_->reset_slot(slot); }
void Forward::bind_slot_image(std::uint32_t slot, const strix::vision::ImagePromptPlan& plan,
                              const std::array<std::uint8_t, 32>& axis) {
    impl_->bind_slot_image(slot, plan, axis);
}
void Forward::clear_slot_image(std::uint32_t slot) { impl_->clear_slot_image(slot); }
bool Forward::has_slot_image(std::uint32_t slot) const noexcept { return impl_->slot_image(slot) != nullptr; }
void Forward::bind_slot(std::uint32_t slot) {
    if (impl_->seqs.empty()) throw std::logic_error("hy4 hip forward: configure_slots first");
    impl_->bind_slot(slot);
}
const float* Forward::forward_slots(const session::SlotRows* groups, std::uint32_t n, const std::uint32_t* tokens,
                                    std::uint32_t eager) {
    impl_->ensure_engram_reader();
    return impl_->forward_slots(groups, n, tokens, eager);
}
bool Forward::prompt_windows() const noexcept {
    return impl_->rmax != 0U && (impl_->first != 0U || impl_->last != impl_->c.layers);
}
void Forward::forward_slot_prompt(const session::SlotRows& piece, const std::uint32_t* tokens, const SeamHand& hand) {
    impl_->ensure_engram_reader();
    impl_->forward_slot_prompt(piece, tokens, hand);
}
void Forward::export_slot_hidden(float* host, std::uint32_t rows) const {
    const auto& m = *impl_;
    if (m.last == m.c.layers || rows == 0U || rows > m.vr.max) throw std::invalid_argument("invalid Hy4 slot seam export");
    check(hipMemcpy(host, m.vr.x0, rows * seam_fp32_row_bytes(), hipMemcpyDeviceToHost), "Hy4 slot seam export");
}
void Forward::import_slot_hidden(const float* host, std::uint32_t rows) const {
    const auto& m = *impl_;
    if (m.first == 0U || rows == 0U || rows > m.vr.max) throw std::invalid_argument("invalid Hy4 slot seam import");
    check(hipMemcpyAsync(m.vr.x0, host, rows * seam_fp32_row_bytes(), hipMemcpyHostToDevice, m.s), "Hy4 slot seam import");
}
std::string Forward::slot_state_layout() const {
    const auto& m = *impl_;
    return "hy4-slot-state/v1 layers=" + std::to_string(m.c.layers) +
           " first=" + std::to_string(m.first) + " last=" + std::to_string(m.last) +
           " context=" + std::to_string(m.context) +
           " launch_rows=" + std::to_string(m.state_launch_rows) +
           " vr=" + std::to_string(m.vr.max) +
           " hidden=" + std::to_string(m.c.hidden) +
           " vocab=" + std::to_string(m.c.vocab) +
           " window=" + std::to_string(m.c.window) +
           " nx=" + std::to_string(m.nx.on ? 1U : 0U) +
           " nx_idx=" + std::to_string(m.c.nextn_indexed) +
           " df=" + std::to_string(m.df.on ? 1U : 0U) +
           " df_layers=" + std::to_string(m.df.layers) +
           " df_sparse=" + std::to_string(m.df.sparse ? 1U : 0U) +
           " df_slots=" + std::to_string(m.df.selection_slots);
}
std::size_t Forward::slot_state_bytes(std::uint32_t rows) const {
    std::size_t bytes = std::size_t{rows} * sizeof(std::uint32_t);
    impl_->slot_state_pieces(rows, [&](const void*, std::size_t n) { bytes += n; });
    bytes += impl_->dfly_state_bytes(rows);
    return bytes;
}
void Forward::export_slot_state(std::uint32_t lane, std::uint32_t rows, std::span<std::byte> state) {
    auto& m = *impl_;
    if (state.size() != slot_state_bytes(rows) || m.book.committed(lane) != rows ||
        std::ranges::any_of(m.book.pending(), [lane](const auto& group) { return group.slot == lane; }))
        throw std::invalid_argument("Hy4 capture requires the slot's committed frontier");
    m.bind_slot(lane);
    const auto ids = std::as_bytes(std::span(m.tokens));
    std::ranges::copy(ids, state.begin());
    auto* out = state.data() + ids.size();
    m.slot_state_pieces(rows, [&](const void* src, std::size_t bytes) {
        check(hipMemcpyAsync(out, src, bytes, hipMemcpyDeviceToHost, m.s), "Hy4 slot state export");
        out += bytes;
    });
    m.export_dfly_state(rows, out);
    sync();
}
void Forward::import_slot_state(std::uint32_t lane, std::uint32_t rows, std::span<const std::byte> state) {
    auto& m = *impl_;
    if (state.size() != slot_state_bytes(rows) || !m.book.pending().empty())
        throw std::invalid_argument("invalid Hy4 slot restore");
    const auto id_bytes = std::size_t{rows} * sizeof(std::uint32_t);
    std::vector<std::uint32_t> ids(rows);
    if (rows != 0U) std::memcpy(ids.data(), state.data(), id_bytes);
    if (std::ranges::any_of(ids, [&](auto id) { return id >= m.c.vocab; }))
        throw std::invalid_argument("invalid token ID in Hy4 slot state");
    std::size_t cache_bytes = 0;
    m.slot_state_pieces(rows, [&](const void*, std::size_t bytes) { cache_bytes += bytes; });
    m.validate_dfly_state(rows, state.data() + id_bytes + cache_bytes);
    m.reset_slot(lane);
    const auto* in = state.data() + id_bytes;
    m.slot_state_pieces(rows, [&](void* dst, std::size_t bytes) {
        check(hipMemcpyAsync(dst, in, bytes, hipMemcpyHostToDevice, m.s), "Hy4 slot state restore");
        in += bytes;
    });
    m.import_dfly_state(rows, in);
    sync();
    m.tokens = std::move(ids);
    m.pos = rows;
    m.book.set_committed(lane, rows);
}

bool Forward::supports_mtp_round() const { return impl_->supports_mtp_round(); }
void Forward::mtp_slot_rows(std::span<const MtpSlotRow> input, bool post) {
    session::for_each_slot_row_pass(input, std::min(impl_->vr.max, kMtpPassRows), rows::kMaxVerifyRows,
                                    [&](auto pass) { impl_->mtp_slot_rows(pass, post); });
}
std::uint32_t* Forward::mtp_round_feed() { return impl_->nx.round_feed; }
void Forward::mtp_round_read(std::uint32_t count, std::uint32_t* host) {
    const auto* feed = impl_->nx.round_feed;
    if (!feed || !host || count > kMtpRoundFeed) throw std::invalid_argument("hy4 HIP: invalid MTP round read");
    check(hipMemcpyAsync(host, feed, count * sizeof(std::uint32_t), hipMemcpyDeviceToHost, impl_->s), "MTP feed read");
    check(hipStreamSynchronize(impl_->s), "MTP feed sync");
    // The host owns the returned words immediately. Device consumers can use
    // mtp_round_feed() directly. Count successful host joins without logging IDs.
    if (impl_->trace_mtp_reads)
        std::fprintf(stderr, "hy4 MTP feed read=%llu words=%u\n",
                     static_cast<unsigned long long>(++impl_->mtp_reads), count);
}
bool Forward::slot_prefill_uses_verify_rows() const noexcept { return impl_->rmax == 0U; }
void Forward::commit_slots(const std::uint32_t* accept) { impl_->commit_slots(accept); }
const std::vector<float>& Forward::slot_prompt_logits() const noexcept { return impl_->slot_last; }
std::span<const std::uint32_t> Forward::rows_greedy() const noexcept { return impl_->vr.greedy; }
const std::vector<float>& Forward::rows_logits() const noexcept { return impl_->vr.logits_host; }
void Forward::commit_rows(std::uint32_t k) { impl_->commit_rows(k); }
void Forward::discard_rows() {
    if (impl_->vr.rows != 0U) impl_->commit_rows(0U);
}
void Forward::set_rows_expert_union(bool on) noexcept { impl_->vr.expert_union = on; }
std::uint64_t Forward::tensor_bytes(const std::string& name) const noexcept {
    const auto it = impl_->w.find(name);
    return it == impl_->w.end() ? 0U : it->second.bytes;
}
void Forward::enable_tp(std::uint32_t rank, TpGather gather, bool turbo, bool fast) {
    auto& im = *impl_;
    const Config& c = im.c;
    if (im.tp.gather.fn != nullptr) throw std::logic_error("hy4 hip forward: enable_tp already configured (use stage/publish_tp_world to toggle)");
    if (rank > 1U || gather.fn == nullptr) throw std::invalid_argument("hy4 hip forward: tensor parallelism needs rank 0|1 and a gather");
    if (im.first != 0U || im.last != c.layers) throw std::logic_error("hy4 hip forward: tensor parallelism needs a whole-model rank");
    if (!im.iu4.copies.empty())  // the rank's row shares are not the registered whole tensors: they would read Q8_0 silently
        throw std::logic_error("hy4 hip forward: decode_iu4 copies are one node / layer split only (tensor-parallel rows unbound)");
    if (im.rot_head.rows != 0U)  // the head launch reads the whole matrix: a vocabulary half is not a bound form
        throw std::logic_error("hy4 hip forward: the rot-lut head is one node / layer split only (tensor-parallel rows unbound)");
    // decode_q6 copies (im.q6) bind cleanly to TP2 row shares via strix::q6p::find_q6p32_slice (row-major Q6P32).
    // Both ranks agree on decode_q6 via the resolved profile fingerprint in exchange_hello; opt-out: STRIX_HY4_DECODE_Q6=off / STRIX_Q6P=0.
    // the joins assume the flash presets (32 indexed / 64 sliding heads), the combine's 16 x 1536 slot rows and even
    // split dimensions (tp::half refuses odd ones)
    for (std::uint32_t l = 0; l < c.layers; ++l)
        if (c.heads[l] != (c.indexed[l] != 0U ? 32U : 64U)) throw std::invalid_argument("hy4 hip forward: tp head layout");
    if (c.top_k != 16U || c.latent != 1536U || c.hidden != 3072U) throw std::invalid_argument("hy4 hip forward: tp slot layout");
    (void)htp::half(c.vocab, rank);
    (void)htp::half(c.dense_ff, rank);
    (void)htp::moe(rank, c.top_k, c.latent, c.shared_ff);
    im.screened_head.reset();
    im.tp.int8_wire = rows::tp_int8_wire_enabled(turbo);
    im.tp.bf16 = strix::envcfg::flag("STRIX_HY4_TP_JOIN_BF16", true);
    im.tp.engram_shard = rows::tp_engram_shard_enabled();
    const bool want_ar85 = rows::tp_allreduce85_enabled(fast || turbo);
    im.tp.ar85 = htp::make_allreduce_85_plan(c, rank, 2U, want_ar85);
    if (im.tp.ar85.active && !im.ar85_weights_compatible()) {
        im.tp.ar85 = htp::make_allreduce_85_plan(c, rank, 2U, false);
    }
    const bool want_ep2 = rows::tp_ep2_enabled();
    if (im.tp.ep2_loaded_rank >= 0 && (!want_ep2 || im.tp.ep2_loaded_rank != static_cast<std::int32_t>(rank))) {
        throw std::logic_error("hy4 hip forward: EP2 load-sharded rank disagrees with enable_tp");
    }
    im.tp.ep2 = htp::make_id_ep2_plan(c.experts, rank, 2U, want_ep2);
    if (im.tp.ep2.active && !im.ep2_weights_compatible(im.tp.ep2)) {
        if (im.tp.ep2_sharded) throw std::logic_error("hy4 hip forward: load-sharded EP2 weights incompatible");
        im.tp.ep2 = htp::make_id_ep2_plan(c.experts, rank, 2U, false);
    }
    im.allocate_tp();
    im.build_ar85_col_splits();
    im.shard_ep2_experts();
    im.tp.rank = rank;
    im.tp.world = 2U;
    im.tp.gather = gather;
    im.tp.calls = 0;
    // both ranks must agree (the wire halves the message: a disagreement fails at the first gather's size check)
    im.tp.verify_split_head = rows::tp_verify_split_head_enabled();
    im.tp.width_graphs = strix::envcfg::flag("STRIX_HY4_TP_WIDTH_GRAPHS", true);
    if (im.vrows_graphs) im.vrows_graphs->clear();
    if (im.df.graphs) im.df.graphs->clear();
}
void Forward::stage_tp_world(bool local_one_node, std::uint64_t epoch) {
    auto& im = *impl_;
    if (im.tp.gather.fn == nullptr)
        throw std::logic_error("hy4 hip forward: tp world switch requires enable_tp at startup");
    if (local_one_node && (im.tp.ep2_sharded || im.tp.ep2.active))
        throw std::logic_error("hy4 hip forward: cannot switch to local one-node mode when tp_ep2_active()");
    if (im.vr.rows != 0U)
        throw std::logic_error("hy4 hip forward: cannot switch tp world with uncommitted verify rows");
    sync();
    im.cancel_bonus_engram();
    if (im.vrows_graphs) im.vrows_graphs->clear();
    if (im.df.graphs) im.df.graphs->clear();
    if (!local_one_node) {
        im.tp.flip = 0U;
        im.tp.engram_wire_flip = 0U;
    }
    im.tp.staged_epoch = epoch;
}
void Forward::publish_tp_world(bool local_one_node, std::uint64_t epoch) noexcept {
    auto& im = *impl_;
    if (local_one_node) {
        if (!im.tp_local_scope) im.tp_local_scope.emplace(im.tp);
    } else {
        im.tp_local_scope.reset();
    }
    im.tp.ownership_epoch = epoch;
}
std::uint32_t Forward::tp_world() const noexcept { return impl_->tp.world; }
std::uint64_t Forward::tp_ownership_epoch() const noexcept { return impl_->tp.ownership_epoch; }
std::uint64_t Forward::dfly_bytes() const noexcept { return impl_->df.bytes; }
std::uint64_t Forward::nextn_bytes() const noexcept {
    if (!impl_->nx.on) return 0U;
    const std::string prefix = "blk." + std::to_string(impl_->c.layers) + ".";
    std::uint64_t total = 0U;
    for (const auto& [name, tensor] : impl_->w)
        if (name.starts_with(prefix)) total += tensor.bytes;
    return total;
}
std::uint32_t Forward::tp_gathers_per_step() const noexcept {
    if (impl_->tp.world != 2U) return 0U;
    if (impl_->tp.ar85.active) return impl_->tp.ar85.total_collectives;
    return htp::step_count(htp::dims_of(impl_->c)).gathers;
}
bool Forward::tp_allreduce85_active() const noexcept {
    return impl_->tp.world == 2U && impl_->tp.ar85.active;
}
bool Forward::tp_int8_wire_active() const noexcept {
    return impl_->tp.world == 2U && impl_->tp.int8_wire;
}
bool Forward::tp_ep2_active() const noexcept {
    return impl_->tp.ep2_sharded || (impl_->tp.world == 2U && impl_->tp.ep2.active);
}
std::uint64_t Forward::tp_ep2_saved_bytes() const noexcept {
    return impl_->tp.ep2_saved_bytes;
}
std::string Forward::tp_receipt() const {
    if (impl_->tp.world != 2U) return "hy4 tp: off (one node)";
    const auto eshard = impl_->tp_engram_shard_plan();
    const std::string ep2_tag = impl_->tp.ep2.active
        ? ", id-ep2 [" + std::to_string(impl_->tp.ep2.expert_first) + "," +
              std::to_string(impl_->tp.ep2.expert_end) + ") saved=" +
              std::to_string(static_cast<double>(impl_->tp.ep2_saved_bytes) / 1073741824.0) + " GiB"
        : std::string{};
    if (impl_->tp.ar85.active) {
        const auto wb = impl_->tp.ar85.wire_budget(1U);
        const std::uint64_t sent = impl_->tp.int8_wire ? wb.int8_total_bytes
                                 : impl_->tp.bf16      ? wb.bf16_total_bytes
                                                       : std::uint64_t{wb.hidden_allreduces} * wb.elems_per_allreduce * 4U + wb.head_pick_bytes;
        return "hy4 tp: rank " + std::to_string(impl_->tp.rank) +
               " of 2 (allreduce85 col-split attn_output/ffn_down/shexp_down, " +
               (impl_->tp.ep2.active ? "routed id-ep2 local pre-combine" : "routed slots 8 + 8 local pre-combine") +
               ", vocab halves" + ep2_tag +
               (eshard.active ? ", engram ordinal shard" : "") +
               (impl_->df.tp ? ", dfly vocab shard" : "") + "); " +
               std::to_string(wb.collectives) + " collectives per step, " + std::to_string(sent / 1024U) +
               " KiB sent per rank per step (joins " +
               (impl_->tp.int8_wire ? "int8_g256 wire" : impl_->tp.bf16 ? "bf16 exact wire" : "f32") + "); " +
               std::to_string(impl_->tp.calls) + " collectives so far";
    }
    const auto n = htp::step_count(htp::dims_of(impl_->c));
    const std::uint64_t logits = 4U * std::uint64_t{impl_->c.vocab / 2U};  // the FP32 logits join (not BF16-rounded)
    const std::uint64_t sent = impl_->tp.int8_wire ? (n.bytes - logits) / 4U + logits
                             : impl_->tp.bf16      ? (n.bytes - logits) / 2U + logits
                                                   : n.bytes;
    return "hy4 tp: rank " + std::to_string(impl_->tp.rank) + " of 2 (heads, o_proj / FFN / shared rows, " +
           (impl_->tp.ep2.active ? "routed id-ep2 local pre-combine" : "routed slots 8 + 8") +
           ", vocab halves" + ep2_tag +
           (eshard.active ? ", engram ordinal shard" : "") +
           (impl_->df.tp ? ", dfly vocab shard" : "") + "); " +
           std::to_string(n.gathers) + " gathers per step, " + std::to_string(sent / 1024U) + " KiB sent per rank per step (joins " +
           (impl_->tp.int8_wire ? "int8_g256 wire" : impl_->tp.bf16 ? "bf16 exact wire" : "f32") + "); " + std::to_string(impl_->tp.calls) + " gathers so far";
}
const std::vector<float>& Forward::prefill(const std::vector<std::uint32_t>& prompt) {
    if (impl_->tp.ep2_sharded) {
        throw std::logic_error(
            "hy4 hip forward: prefill() requires all 512 experts resident "
            "(STRIX_HY4_TP_EP2=1 sharded trunk experts to rank-local half; run prefill before enable_tp or use --prompt-rows 0)");
    }
    const Impl::TpOneNode one(impl_->tp);  // each TP rank runs the whole prompt
    return impl_->prefill(prompt);
}
Forward::~Forward() = default;
const float* Forward::rows_hidden() const noexcept { return impl_->vr.xn; }
bool Forward::has_nextn() const noexcept { return impl_->nx.on; }
bool Forward::has_int4_experts() const noexcept {
    for (const auto& [name, tensor] : impl_->w)
        if (tensor.type == strix::hy4::kTensorTypeInt4G128 && name.starts_with("blk.")) return true;
    return false;
}
bool Forward::has_dfly() const noexcept { return impl_->df.on; }
bool Forward::dfly_supports_tp_shard() const noexcept {
    const auto& d = impl_->df;
    return d.on && d.full_lc && d.device_chain && (impl_->c.vocab % 2U == 0U);
}
void Forward::set_dfly_tp(bool on) {
    if (on && impl_->tp.world != 2U) throw std::logic_error("hy4 hip forward: set_dfly_tp needs enable_tp");
    impl_->df.tp = on;
}
const spec::BlockPolicy& Forward::dfly_policy() const noexcept { return impl_->df.policy; }
void Forward::dfly_hidden(const float* device_row, std::uint32_t position) {
    impl_->dfly_hidden(device_row, position);
}
bool Forward::dfly_confidence() const noexcept { return impl_->df.confidence; }
void Forward::dfly_block(std::uint32_t anchor, std::uint32_t pos, std::uint32_t k, std::uint32_t* proposals,
                         float* confidence, std::span<const std::uint32_t> prefix) {
    impl_->maybe_prefetch_bonus_engram(pos, anchor);
    if (impl_->df.tp) {
        impl_->dfly_block(anchor, pos, k, proposals, confidence, prefix);
        return;
    }
    const Impl::TpOneNode one(impl_->tp);
    impl_->dfly_block(anchor, pos, k, proposals, confidence, prefix);
}
bool Forward::dfly_room(std::uint64_t pos, std::uint32_t rows) const noexcept { return impl_->dfly_room(pos, rows); }
std::uint64_t Forward::dfly_blocks() const noexcept { return impl_->df.blocks; }
double Forward::dfly_ms() const noexcept { return impl_->df.ms; }
void Forward::set_nextn_row_loop(bool on) noexcept { impl_->nx.row_loop = on; }
void Forward::set_nextn_head(NextnHead head) { impl_->nx.head = head; }
void Forward::set_nextn_tp(bool on) {
    if (on && impl_->tp.world != 2U) throw std::logic_error("hy4 hip forward: set_nextn_tp needs enable_tp");
    impl_->nx.tp = on;
}
Forward::NextnOut Forward::nextn_rows(const std::uint32_t* tokens, const float* hidden, std::uint32_t rows, std::uint32_t pos0, bool want_top,
                                      std::uint32_t outputs) {
    if (want_top && rows != 0U && pos0 + rows == impl_->pos)
        impl_->maybe_prefetch_bonus_engram(impl_->pos, tokens[rows - 1U]);
    // the drafter: one-node form on the rank that runs it, or (set_nextn_tp, both ranks call it) tensor-parallel
    if (impl_->nx.tp) return impl_->nextn_rows(tokens, hidden, rows, pos0, want_top, outputs);
    const Impl::TpOneNode one(impl_->tp);
    return impl_->nextn_rows(tokens, hidden, rows, pos0, want_top, outputs);
}
const std::vector<float>& Forward::nextn_logits() {
    const Impl::TpOneNode one(impl_->tp);
    return impl_->nextn_logits();
}
void Forward::set_prompt_hidden(std::function<void(const float*, std::uint32_t, std::uint32_t)> sink) {
    if (sink && impl_->rmax && !impl_->nx.ph) throw std::logic_error("hy4 hip forward: prompt hidden rows need ForwardOptions::nextn");
    if (!sink) {
        impl_->nx.prompt_kv = false;
        impl_->nx.defer_prompt_kv = false;
        impl_->nx.deferred_prompt_kv_rows = 0;
    }
    impl_->nx.sink = std::move(sink);
}
void Forward::set_prompt_kv(bool on, bool defer_single_window) {
    impl_->nx.prompt_kv = on && strix::envcfg::flag("STRIX_HY4_PROMPT_KV_WIDE", true);
    impl_->nx.defer_prompt_kv = defer_single_window;
}
void Forward::settle_prompt_kv() {
    const auto rows = impl_->nx.deferred_prompt_kv_rows;
    if (!rows) return;
    impl_->nextn_prompt_kv(0, rows, 0);
    impl_->nx.deferred_prompt_kv_rows = 0;
}
std::uint32_t Forward::prompt_kv_rows() const noexcept { return impl_->nx.kv_written; }
float* Forward::alloc_f32(std::size_t floats) {
    void* p = nullptr;
    check(hipMalloc(&p, std::max<std::size_t>(1U, floats) * sizeof(float)), "hipMalloc f32");
    return static_cast<float*>(p);
}
void Forward::free_f32(float* p) noexcept {
    if (p) (void)hipFree(p);
}
void Forward::copy_f32_async(float* dst, const float* src, std::size_t floats) {
    check(hipMemcpyAsync(dst, src, floats * sizeof(float), hipMemcpyDeviceToDevice, impl_->s), "f32 device copy");
}
void Forward::read_ids(const std::uint32_t* device, std::uint32_t n, std::uint32_t* host) {
    const std::uint32_t* top = impl_->nx.top;  // the next-token ids are host-resident (written after the call's sync)
    if (top && device >= top && device + n <= top + kNextnRows) {
        std::copy(device, device + n, host);
        return;
    }
    check(hipMemcpyAsync(host, device, std::size_t{n} * sizeof(std::uint32_t), hipMemcpyDeviceToHost, impl_->s), "id read");
    check(hipStreamSynchronize(impl_->s), "id read sync");
}
void Forward::read_f32(const float* device, std::size_t floats, float* host) {
    check(hipMemcpyAsync(host, device, floats * sizeof(float), hipMemcpyDeviceToHost, impl_->s), "f32 read");
    check(hipStreamSynchronize(impl_->s), "f32 read sync");
}
void Forward::write_f32(float* device, const float* host, std::size_t floats) {
    check(hipMemcpyAsync(device, host, floats * sizeof(float), hipMemcpyHostToDevice, impl_->s), "f32 write");
    check(hipStreamSynchronize(impl_->s), "f32 write sync");
}
const Config& Forward::config() const noexcept { return impl_->c; }
const LoadReport& Forward::load_report() const noexcept { return impl_->report; }
std::uint32_t Forward::position() const noexcept { return impl_->pos; }
void Forward::rewind() {
    impl_->cancel_bonus_engram();
    if (impl_->pos == 0U || impl_->tokens.empty()) throw std::logic_error("hy4 hip forward: rewind before any step");
    --impl_->pos;
    impl_->tokens.pop_back();
}
bool Forward::has_head() const noexcept { return impl_->last == impl_->c.layers; }
bool Forward::has_embedding() const noexcept { return impl_->first == 0U; }
const std::vector<float>& Forward::step(std::uint32_t token, std::vector<float>& state) { return impl_->step(token, state); }
std::uint32_t Forward::step_greedy(std::uint32_t token) {
    if (!has_head()) throw std::logic_error("hy4 hip forward: step_greedy needs the head");
    std::vector<float> state;
    (void)impl_->step(token, state, true);
    return impl_->greedy_token;
}
std::uint32_t Forward::step_greedy(std::uint32_t token, std::vector<float>& state) {
    if (!has_head()) throw std::logic_error("hy4 hip forward: step_greedy needs the head");
    (void)impl_->step(token, state, true);
    return impl_->greedy_token;
}
const std::vector<float>& Forward::prefill_window(std::span<const std::uint32_t> tokens, std::uint32_t start, bool head) {
    return impl_->stage_window(tokens, start, head);
}
void* Forward::seam_rows() const noexcept { return impl_->seam; }
std::uint32_t Forward::window_rows(std::uint32_t prompt) const { return impl_->window_rows(prompt); }
void* Forward::range_seam() { return impl_->range_seam(); }
const std::vector<float>& Forward::range_window(std::span<const std::uint32_t> tokens, std::uint32_t start, std::uint32_t first_layer,
                                                std::uint32_t last_layer, bool head, bool resident) {
    if (impl_->tp.ep2_sharded) {
        throw std::logic_error(
            "hy4 hip forward: range_window() requires all 512 experts resident "
            "(STRIX_HY4_TP_EP2=1 sharded trunk experts to rank-local half; run prefill before enable_tp or use --prompt-rows 0)");
    }
    const Impl::TpOneNode one(impl_->tp);  // the stage form: one-node work on this rank's layer range, no gather
    return impl_->range_window(tokens, start, first_layer, last_layer, head, resident);
}
void Forward::record_prompt(std::span<const std::uint32_t> ids) { impl_->record_prompt(ids); }
void Forward::prefetch_engram_window(std::uint32_t start, std::uint32_t rows) { impl_->prefetch_engram_window(start, rows); }
std::uint64_t Forward::rows_bytes(std::uint32_t layer, std::uint32_t p0, std::uint32_t p1) const { return impl_->rows_bytes(layer, p0, p1); }
void Forward::export_rows(std::uint32_t layer, std::uint32_t p0, std::uint32_t p1, std::span<std::byte> out) {
    impl_->rows_copy(layer, p0, p1, out.data(), out.size(), true);
}
void Forward::import_rows(std::uint32_t layer, std::uint32_t p0, std::uint32_t p1, std::span<const std::byte> in) {
    impl_->rows_copy(layer, p0, p1, const_cast<std::byte*>(in.data()), in.size(), false);
}
std::function<void()> Forward::export_rows_async(std::uint32_t layer, std::uint32_t p0, std::uint32_t p1, std::span<std::byte> out) {
    return impl_->export_rows_async(layer, p0, p1, out);
}
std::function<void()> Forward::import_rows_async(std::uint32_t layer, std::uint32_t p0, std::uint32_t p1, std::span<const std::byte> in) {
    return impl_->import_rows_async(layer, p0, p1, in);
}
std::byte* Forward::alloc_ring_pinned(std::size_t bytes) { return impl_->ring_io.alloc_pinned(bytes); }
void Forward::free_ring_pinned(std::byte* ptr) noexcept { impl_->ring_io.free_pinned(ptr); }
std::uint64_t Forward::cache_bytes(std::uint32_t layer, std::uint32_t positions) const {
    std::uint64_t n = 0;
    for (const auto& p : impl_->cache_pieces(layer, positions)) n += std::uint64_t{p.elements} * sizeof(std::uint16_t);
    return n;
}
void Forward::export_cache(std::uint32_t layer, std::uint32_t positions, std::span<std::byte> out) {
    impl_->cache_copy(layer, positions, out.data(), out.size(), true);
}
void Forward::import_cache(std::uint32_t layer, std::uint32_t positions, std::span<const std::byte> in) {
    impl_->cache_copy(layer, positions, const_cast<std::byte*>(in.data()), in.size(), false);
}
void Forward::seat(std::uint32_t positions) { impl_->seat(positions); }
void Forward::feed_prompt_hidden(const float* rows, std::uint32_t p0, std::uint32_t n) {
    if (impl_->nx.sink) impl_->nx.sink(rows, p0, n);
}
const std::vector<float>& Forward::prompt_tail(std::span<const std::uint32_t> tokens) {
    if (!has_head() || !has_embedding()) throw std::logic_error("hy4 hip forward: prompt tail on a whole-model rank");
    std::vector<float> state;
    const std::vector<float>* out = &impl_->empty;
    for (const auto id : tokens) {
        if (id >= impl_->c.vocab) throw std::invalid_argument("hy4 hip forward: token outside the vocabulary");
        out = &impl_->step(id, state);
        impl_->prompt_hidden_step();
    }
    return *out;
}
std::size_t Forward::seam_row_bytes() const noexcept { return impl_->seam_wire_row_bytes(); }
std::size_t Forward::seam_fp32_row_bytes() const noexcept { return impl_->seam_fp32_row_bytes(); }
strix::pair::layers::SeamFormat Forward::seam_format() const noexcept { return impl_->seam_format(); }
void* Forward::stream_handle() const noexcept { return impl_->s; }
void Forward::sync() {
    impl_->ring_io.sync_streams();
    check(hipStreamSynchronize(impl_->s), "forward sync");
}
void Forward::reset() noexcept {
    // Outstanding H2D reads must finish before pooled Engram slabs can be reused.
    if (impl_->s && (!impl_->engram_windows.empty() || impl_->res_start != Impl::kNoResident))
        (void)hipStreamSynchronize(impl_->s);
    impl_->nx.deferred_prompt_kv_rows = 0;
    if (impl_->df.on && impl_->bound < impl_->df.history.size()) {
        auto& history = impl_->df.history[impl_->bound];
        history.predecessor = ~0U;
        std::ranges::fill(history.selected, ~0U);
    }
    impl_->pos = 0;
    impl_->tokens.clear();
    impl_->res_start = Impl::kNoResident;
    impl_->res_layer = 0;
    impl_->res_attn_ready = false;
    impl_->res_engram_any_off = false;
    impl_->ring_io.reset_exported();
    impl_->engram_release_all();
    impl_->times = {};
}
const std::vector<std::uint32_t>& Forward::token_history() const noexcept { return impl_->tokens; }
std::string Forward::state_layout() const {
    const auto& m = *impl_;
    std::string key = "hy4-hip-state v1 layers=" + std::to_string(m.c.layers) + " first=" + std::to_string(m.first) +
                      " last=" + std::to_string(m.last) + " context=" + std::to_string(m.context) +
                      " launch_rows=" + std::to_string(m.state_launch_rows) + " regions=" + std::to_string(m.state_regions.size());
    for (const auto& r : m.state_regions) key += " " + r.name + ":" + std::to_string(r.bytes);
    return key;
}
void Forward::save_state(const std::filesystem::path& file) const {
    auto& m = *impl_;
    m.cancel_bonus_engram();
    if (m.nx.on) throw std::logic_error("hy4 state image: the next-token block's caches are not in the image (nextn off)");
    if (m.seqs.size() > 1U) throw std::logic_error("hy4 state image: one sequence only (slots configured)");
    if (m.vr.rows != 0U) throw std::logic_error("hy4 state image: save between a verify pass and its commit_rows");
    namespace si = strix::session::state_image;
    si::Image im;
    im.layout = state_layout();
    im.position = m.pos;
    im.tokens = m.tokens;
    check(hipStreamSynchronize(m.s), "state image sync");
    for (const auto& r : m.state_regions) {
        si::Region reg{r.name, std::vector<std::byte>(r.bytes)};
        check(hipMemcpy(reg.bytes.data(), r.p, r.bytes, hipMemcpyDeviceToHost), "state image read");
        im.regions.push_back(std::move(reg));
    }
    si::save(file, im);
}
void Forward::load_state(const std::filesystem::path& file) {
    auto& m = *impl_;
    m.cancel_bonus_engram();
    if (m.nx.on) throw std::logic_error("hy4 state image: the next-token block's caches are not in the image (nextn off)");
    if (m.seqs.size() > 1U) throw std::logic_error("hy4 state image: one sequence only (slots configured)");
    if (m.vr.rows != 0U) throw std::logic_error("hy4 state image: load between a verify pass and its commit_rows");
    namespace si = strix::session::state_image;
    const auto im = si::load(file, state_layout());
    if (im.tokens.size() != im.position || im.position > m.context)
        throw std::runtime_error("hy4 state image: position " + std::to_string(im.position) + " with " + std::to_string(im.tokens.size()) +
                                 " tokens (context " + std::to_string(m.context) + ")");
    if (im.regions.size() != m.state_regions.size()) throw std::runtime_error("hy4 state image: region count");
    for (std::size_t i = 0; i < im.regions.size(); ++i) {
        const auto& r = m.state_regions[i];
        if (im.regions[i].name != r.name || im.regions[i].bytes.size() != r.bytes)
            throw std::runtime_error("hy4 state image: region " + im.regions[i].name + " is not " + r.name);
        check(hipMemcpy(r.p, im.regions[i].bytes.data(), r.bytes, hipMemcpyHostToDevice), "state image write");
    }
    for (const auto t : im.tokens)
        if (t >= m.c.vocab) throw std::runtime_error("hy4 state image: token outside the vocabulary");
    m.pos = static_cast<std::uint32_t>(im.position);
    m.tokens.assign(im.tokens.begin(), im.tokens.end());
    m.times = {};
}
void Forward::set_timing(bool on) noexcept { impl_->timing = on; }
const StepTimes& Forward::times() const noexcept { return impl_->times; }

Forward::ExecState Forward::exec_state() const {
    const auto* m = impl_.get();
    ExecState e;
    e.context = m->context;
    e.group_cap = m->group_cap;
    e.latent = m->latent;
    e.token_keys = m->tkeys;
    e.group_keys = m->gkeys;
    e.query_image = m->qt;
    e.cos_idx = m->cos_idx;
    e.sin_idx = m->sin_idx;
    e.cos_swa = m->cos_swa;
    e.sin_swa = m->sin_swa;
    e.device_position = m->dpos;
    e.flag = m->flag;
    e.hc_partial = m->partial;
    e.iota = m->iota;
    e.list_n = m->list_n;
    e.host_list_n = m->stage ? m->stage->list_n : nullptr;
    e.index_list = m->ilist;
    e.score_keys = m->skeys;
    e.hist = m->hist0;
    e.gate_codes = m->pcodes;
    e.down_codes = m->dcodes;
    e.gate_deltas = m->pdeltas;
    e.gate_sums = m->psums;
    e.down_deltas = m->ddeltas;
    e.down_sums = m->dsums;
    e.expert_status = m->dstatus_all;
    e.greedy_partials = m->greedy_partials;
    e.greedy_bytes = m->greedy_bytes;
    e.greedy_reply = m->greedy_reply;
    for (const auto& [layer, w1] : m->engram_w1) e.engram_w1.emplace(layer, w1);
    e.engram_stage = m->engram_stage;
    e.engram_read = [m](std::uint32_t ordinal, std::span<const std::uint32_t> tokens, std::uint32_t position,
                        std::span<std::uint8_t> rows) {
        m->ensure_engram_reader();
        if (!m->engram_hash || !m->engram_reader) throw std::logic_error("hy4 exec state: no Engram table");
        std::vector<std::uint64_t> ids(m->c.engram_heads());
        std::vector<strix::engram::RowRequest> req;
        m->fill_engram_requests(tokens, position, ordinal, ids, req);
        if (ids.size() * m->engram_raw_row_bytes() != rows.size()) throw std::invalid_argument("hy4 exec state: Engram rows size");
        m->engram_reader->read(req, rows);
    };
    e.weight = [m](const std::string& name) {
        const auto it = m->w.find(name);
        if (it == m->w.end()) throw std::out_of_range("hy4 exec state: no tensor " + name);
        const auto& t = it->second;
        return ExecWeight{t.p, t.type, t.bytes, t.dims.empty() ? 0U : t.dims.front()};
    };
    return e;
}

}  // namespace strix::hy4::hipbind
