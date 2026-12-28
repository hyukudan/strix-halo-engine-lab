#include "strix/device/graph_inspection.hpp"
#include "strix/weight/admission.hpp"
// CUDA Qwen prefill driver (see include/strix/cuda/qwen_prefill.hpp): model upload, per-block step loop in the HIP
// step order, node state export. The arithmetic lives in the family libraries (qwen_hc, qwen_dense, qwen_gdn, qwen_qsa,
// qwen_moe, qwen_ple, qwen_mtp), each bit-identical to its HIP kernels; this file only wires buffers and order.
//
// HIP step order per layer (src/execution_plan.cpp:100-210; fixture notes/d64-dump-index.txt):
//   [ple (layer 1)] attn_hyper_mix -> {gated_delta_net | indexed_attention (L % 4 == 3)} -> attn_inject -> mlp_hyper_mix
//   -> moe_route -> shared_expert -> moe_experts -> moe_combine -> mlp_inject.
// Block prologue: token_embedding, hyper_expand. The MTP tap is the wide row after layer 47's mlp_inject. The final hyper
// mix and the LM head are not run: the node computes row p itself.
//
// Row-independent steps (HC mixes, dense projections, router, shared and routed experts, inject/combine) may run on
// padded row counts (the MoE needs >= 16 rows, a multiple of 8); steps that carry state across rows (GDN, QSA, PLE)
// run on the exact rows of the block.
#include "strix/env_flags.hpp"
#include "strix/cuda/qwen_prefill.hpp"
#include "qwen_turbo_mode.hpp"
#include "strix/cuda/qwen_model_geometry.hpp"
#include "strix/cuda/qwen_options.hpp"
#include "strix/device/cuda_enumerator.hpp"
#include <cstdlib>
#include "strix/moe_route_bf16.hpp"

#include "strix/cuda/qwen_dense.hpp"
#include "strix/cuda/dense_kernel_ids.hpp"
#include "strix/cuda/qwen_gdn.hpp"
#include "qwen_gdn_replay.hpp"
#include "cuda/core/recur_cuda.cuh"
#include "../../core/head_argmax.cuh"
#include "../../core/head_screened.cuh"
#include "strix/cuda/qwen_hc.hpp"
#include "strix/cuda/qwen_hc_fp16_range.hpp"
#include "strix/cuda/amd_math.cuh"
#include "strix/cuda/qwen_moe.hpp"
#include "strix/cuda/qwen_mtp_defer.hpp"
#include "strix/lever.hpp"
#include "strix/cuda/qwen_mtp_draft.hpp"
#include "strix/cuda/qwen_plemtp.hpp"
#include "strix/ple_table.hpp"
#include "strix/cuda/qwen_qsa.hpp"
#include "qwen_qsa_rowgroup.hpp"
#include "qwen_qsa_segments.hpp"
#include "strix/cuda/qwen_window_budget.hpp"
#include "strix/spec/mtp/mtp_draft_split.hpp"
#include "strix/spec/verify/commit_tail.hpp"
#include "strix/spec/block/window_tap.hpp"
#include "strix/cuda/qwen_transcode.hpp"
#include "strix/cuda/core/moe_route_tap.hpp"
#include "strix/cuda/core/nvfp4_a8_cuda.hpp"
#ifdef STRIX_QWEN_CUDA_DENSE_CORE
#include "qwen_dense_tiles.hpp"
#include <cuda_bf16.h>
#endif
#include "strix/weight/formats/nvfp4_a8_pack.hpp"
#include "strix/described_admission.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/qwen_fused_rows.hpp"
#include "qwen_tier_adapter.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/residency/hybrid_budget.hpp"
#include "strix/serve/startup_phases.hpp"
#include <filesystem>
#include <optional>
#include "strix/cuda/vram_guard.hpp"
#include "strix/qwen_weight_packs.hpp"
#include "strix/qwen/qsa_output_weight_plan.hpp"
#include "strix/lowprec/capability.hpp"
#include "strix/qwen/prefill_allocation.hpp"
#include "strix/rows_fit.hpp"

#include "strix/cuda/amd_math_tables.hpp"

#include <cuda_runtime.h>
#include "strix/levers.hpp"
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <type_traits>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <map>
#include "strix/recurrent_state_policy.hpp"
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#include "strix/startup_markers.hpp"

namespace strix::cuda::qwen_prefill {
namespace {

namespace am = strix::cuda::amdmath;
namespace hc = strix::cuda::qwen_hc;
namespace dn = strix::cuda::qwen_dense;
namespace gdn = strix::cuda::qwen_gdn;
namespace qsa = strix::cuda::qwen_qsa;
namespace moe = strix::cuda::qwen_moe;
namespace pm = strix::cuda::qwen_plemtp;
namespace md = strix::cuda::qwen_mtp_draft;
namespace qmd = strix::cuda::qwen_mtp_defer;

using Clock = std::chrono::steady_clock;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

namespace cohort_plan = ::strix::cuda::qwen_cohort;
constexpr std::uint32_t kMaxStepRows = 8;  // draft chains and native segmented kernels
namespace qx = ::strix::cuda::qwen_exp;

std::uint32_t round_up(std::uint32_t v, std::uint32_t m) { return (v + m - 1U) / m * m; }

// Deferred prompt MTP rows of EVERY block, not only the last (qmd::stash_block): the earlier blocks' MTP calls leave the
// TTFT (3 of 4 blocks at 32K, >= 68 ms each). Bitwise: the same calls with copies of the same inputs, in block order.
inline constexpr strix::lever::Decl mtp_stash_lever{
    .name = "qwen_cuda_mtp_stash", .env = "STRIX_QRTX_MTP_STASH", .exactness = strix::lever::Exactness::bitwise,
    .default_on = true, .source = "tests/qwen_mtp_defer_tests.cpp: stash policy; prefill identity and TTFT ticket pending"};
bool mtp_stash_enabled() {
    static const bool on = strix::lever::select(mtp_stash_lever, {}).on;
    return on;
}

// Published packs (UD-Q4_K_XL) fuse row ranges the engine binds separately: the shared Qwen rules
// (strix/qwen_fused_rows.hpp, row counts from the file's metadata) read them as split row views; packs converted by
// tools/qwen4 already hold the split names and come back unchanged.
gguf::FileInfo read_gguf_split(const std::string& path, const std::string& metadata_path) {
    gguf::FusedRowReceipt receipt;
    auto info = ::strix::qwen_fused::read_part_header(path, metadata_path, &receipt);
    if (!receipt.splits.empty()) std::fprintf(stderr, "qwen cuda load: %s: %s\n", path.c_str(), receipt.line().c_str());
    return info;
}
// The parts of a split GGUF ("...-00001-of-00002.gguf"): every part in order; otherwise the file itself.
std::vector<std::string> model_parts(const std::string& path) { return weight_pack::gguf_parts(path); }
// The host driver owns the admitted runtime shape. Native CUDA leaves still
// specialize their launch ABI, so validate the geometry before using them.
const qx::ModelGeometry& read_model_geometry(const std::string& path) {
    const auto parts = model_parts(path);
    const auto header = gguf::read_file(parts.front());
    const auto& shape = qx::model_geometry(header);
    if (shape.name != qx::kShape.name) {
        throw std::invalid_argument("CUDA Qwen native family '" + std::string(qx::kShape.name) +
            "' cannot bind '" + std::string(shape.name) + "': use its CUDA build (suffix '" +
            std::string(shape.shape_suffix) + "')");
    }
    return shape;
}

struct DriverGeometry {
    explicit DriverGeometry(const qx::ModelGeometry& selected)
        : model(selected), gdn_replay(gdn::replay_shape_for(
            {model.hidden, model.gdn_key_heads, model.gdn_value_heads, model.gdn_head_dim,
             model.conv_kernel, gdn::kA8Pitch})) {}

    const qx::ModelGeometry& model;
    const ::strix::ops::recur::GdnDecodeShape gdn_replay;

    [[nodiscard]] std::uint32_t gdn_offset_z() const { return model.gdn_conv_channels(); }
    [[nodiscard]] std::uint32_t gdn_offset_beta() const { return gdn_offset_z() + model.gdn_value_width(); }
    [[nodiscard]] std::uint32_t gdn_offset_gate() const { return gdn_offset_beta() + model.gdn_value_heads; }
    [[nodiscard]] std::uint32_t gdn_offset_core() const { return gdn_offset_gate() + model.gdn_value_heads; }
    [[nodiscard]] std::uint32_t gdn_stride() const { return gdn_offset_core() + model.gdn_value_width(); }
    [[nodiscard]] std::uint32_t a8_width() const {
        return std::max(model.gdn_value_width(), model.qsa_heads * model.qsa_head_dim);
    }
    [[nodiscard]] std::uint64_t ple_conv_bytes() const { return std::uint64_t{model.expanded()} * pm::kConvHistory * 2U; }
    [[nodiscard]] std::uint64_t gdn_conv_layer_bytes() const {
        return std::uint64_t{model.gdn_conv_channels()} * model.conv_kernel * 2U;
    }
    [[nodiscard]] std::uint32_t kv_row_halfs() const { return 2U * model.qsa_kv_heads * model.qsa_head_dim; }
    [[nodiscard]] std::uint64_t kv_row_bytes() const { return std::uint64_t{kv_row_halfs()} * 2U; }
    [[nodiscard]] std::uint64_t index_row_bytes() const { return std::uint64_t{model.index_head_dim} * 2U; }

    [[nodiscard]] std::string mtp_name(const char* tail) const {
        return "blk." + std::to_string(model.layers) + "." + tail;
    }
};

bool ends_with(const std::string& s, const char* tail) {
    const std::size_t n = std::strlen(tail);
    return s.size() >= n && s.compare(s.size() - n, n, tail) == 0;
}
// Storage the kernels take for a tensor of another type (the GSQ-RCO IQ build): Q8_0 for the A8 dense projections, the HC
// mixes, the PLE projections, the embedding and the head; FP32 for the small vectors and the router; else as stored
// (routed experts: native kernels; BF16 indexer projections; the IQ4_NL PLE table).
enum class Target { native, q8_0, f32 };
Target transcode_target(const gguf::TensorInfo& t) {
    const auto& n = t.name;
    if (t.ggml_type == 0U || n.find("_exps.") != std::string::npos || n.find(".indexer.") != std::string::npos ||
        n.rfind("per_layer_token_embd", 0) == 0)
        return Target::native;
    static const char* q8[] = {".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight", ".attn_q.weight", ".attn_k.weight",
                               ".attn_v.weight", ".attn_output.weight", ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight",
                               ".ffn_down_shexp.weight", "_down.weight", "_up.weight", ".ple_key.weight", ".ple_value.weight",
                               "token_embd.weight"};
    bool to_q8 = n == "output.weight";
    for (const char* tail : q8) to_q8 = to_q8 || ends_with(n, tail);
    if (to_q8) return t.ggml_type == 8U ? Target::native : Target::q8_0;
    return Target::f32;
}
std::uint64_t elements_of(const gguf::TensorInfo& t) {
    std::uint64_t e = 1;
    for (const auto d : t.dimensions) e *= d;
    return e;
}

using QsaOutputLaunch = decltype(&dn::quantize_project);
#if !defined(__CUDA_ARCH__)
QsaOutputLaunch bind_qsa_output_launch(const weight::TensorLaunchPlan& plan) {
    if (plan.launch.selected.strategy != weight::Strategy::native ||
        plan.launch.selected.kernel != kDenseA8ImmaKernel)
        throw std::logic_error("QSA output weight plan has no CUDA launch binding");
    return &dn::quantize_project;
}

#endif
// Per-layer tensors the step loop reads, resolved once after the upload (no name lookups per step).
enum LayerTensor : std::uint32_t { k_attn_gate_weight, k_attn_k_weight, k_attn_k_norm_weight, k_attn_output_weight, k_attn_q_weight, k_attn_q_norm_weight, k_attn_qkv_weight, k_attn_v_weight, k_ffn_down_exps_weight, k_ffn_down_shexp_weight, k_ffn_gate_exps_weight, k_ffn_gate_inp_weight, k_ffn_gate_inp_shexp_weight, k_ffn_gate_shexp_weight, k_ffn_up_exps_weight, k_ffn_up_shexp_weight, k_indexer_k_norm_weight, k_indexer_k_proj_weight, k_indexer_q_norm_weight, k_indexer_q_proj_weight, k_ssm_a, k_ssm_alpha_weight, k_ssm_beta_weight, k_ssm_conv1d_weight, k_ssm_dt_bias, k_ssm_norm_weight, k_ssm_out_weight, k_hc_attn_norm, k_hc_attn_inject, k_hc_ffn_norm, k_hc_ffn_inject, kLayerTensors };
constexpr LayerTensor kDenseRoles[] = {k_attn_qkv_weight, k_attn_gate_weight, k_ssm_out_weight, k_attn_q_weight,
                                      k_attn_k_weight, k_attn_v_weight, k_attn_output_weight, k_ffn_gate_shexp_weight,
                                      k_ffn_up_shexp_weight, k_ffn_down_shexp_weight};
#ifdef STRIX_QWEN_CUDA_DENSE_CORE
namespace cc = ::strix::cuda_core;
#include "cuda/core/dense/q8_0_to_bf16.inc"
#endif
constexpr const char* kLayerTensorSuffix[] = {".attn_gate.weight", ".attn_k.weight", ".attn_k_norm.weight", ".attn_output.weight", ".attn_q.weight", ".attn_q_norm.weight", ".attn_qkv.weight", ".attn_v.weight", ".ffn_down_exps.weight", ".ffn_down_shexp.weight", ".ffn_gate_exps.weight", ".ffn_gate_inp.weight", ".ffn_gate_inp_shexp.weight", ".ffn_gate_shexp.weight", ".ffn_up_exps.weight", ".ffn_up_shexp.weight", ".indexer.k_norm.weight", ".indexer.k_proj.weight", ".indexer.q_norm.weight", ".indexer.q_proj.weight", ".ssm_a", ".ssm_alpha.weight", ".ssm_beta.weight", ".ssm_conv1d.weight", ".ssm_dt.bias", ".ssm_norm.weight", ".ssm_out.weight", ".hc_attn_norm.weight", ".hc_attn_inject.weight", ".hc_ffn_norm.weight", ".hc_ffn_inject.weight"};

// Device arena of the uploaded model: one cudaMalloc per tensor (keeps alignment simple; ~1200 tensors).
struct Weights {
    std::map<std::string, void*> tensors;
    std::uint64_t bytes = 0;
    void* get(const std::string& name) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("model tensor not uploaded: " + name);
        return it->second;
    }
};

template <class T> T* dev_alloc(std::uint64_t count, const char* what) {
    void* p = nullptr;
    tiered::require_budget(std::max<std::uint64_t>(count, 1) * sizeof(T), what);
    strix::cuda::require_vram(std::max<std::uint64_t>(count, 1) * sizeof(T), what);
    ck(cudaMalloc(&p, std::max<std::uint64_t>(count, 1) * sizeof(T)), what);
    return static_cast<T*>(p);
}

// Activation and window scratch only (never weights): zeroed so rows a block never computes (padding rows of a 16-row
// window, window rows above an earlier window's) hold finite values and a padding row can never raise a non-finite
// failure word. Zeroed on the legacy stream and waited for here: the engine streams are cudaStreamNonBlocking, so an
// unwaited legacy-stream memset is unordered with their work (a plain cudaMemset in dev_alloc raced the async weight
// uploads and transcodes and zeroed parts of the weights).
template <class T> T* dev_zero(std::uint64_t count, const char* what) {
    T* p = dev_alloc<T>(count, what);
    ck(cudaMemsetAsync(p, 0, std::max<std::uint64_t>(count, 1) * sizeof(T), cudaStreamLegacy), what);
    ck(cudaStreamSynchronize(cudaStreamLegacy), what);
    return p;
}

// Per-session decode state (include/strix/cuda/qwen_prefill.hpp, SessionId). Everything a request owns across windows;
// the engine (Prefill::Impl) holds the weights and the shared activation/window scratch.
// An image prompt bound to one session (Prefill::set_image_rows / set_rotary_rows): the embedding splice, the gathered
// per-row rotary table and the KV row where its overrides end. A block or window with rows of this session below
// boundary() holds no other session (one gathered table and one splice per block) and never runs from a graph.
struct SessionImage {
    cuda_core::ImageRowSplice rows;
    qsa::RopeTable* rope = nullptr;     // the gathered per-row table (cudaMalloc), eager blocks only
    std::uint64_t rope_until = 0;       // blocks with a row below this read `rope` (override_until)
    SessionImage() = default;
    SessionImage(const SessionImage&) = delete;
    SessionImage& operator=(const SessionImage&) = delete;
    ~SessionImage() { if (rope) (void)cudaFree(rope); }
    [[nodiscard]] bool active() const noexcept { return rope != nullptr || rows.active(); }
    [[nodiscard]] std::uint64_t boundary() const noexcept {
        return std::max<std::uint64_t>(rope ? rope_until : 0U, rows.until());
    }
};

struct SessionState {
    SessionId id = 0;
    std::uint64_t target_identity = 0;
    std::uint64_t diagnostic_generation = 0;
    std::vector<std::uint16_t*> kv, raw_index;  // per QSA ordinal: [max_positions][1024] / [max_positions][128]
    std::vector<float*> pooled;                 // per QSA ordinal: pooled index keys [max_blocks][128] (cached across calls)
    std::vector<std::uint32_t> pooled_valid;
    std::uint16_t *mtp_kv = nullptr, *mtp_index = nullptr;  // MTP predictor cache rows
    float* mtp_pooled = nullptr;                // the draft attention's pooled keys over the MTP cache
    std::uint32_t mtp_pooled_valid = 0;
    std::uint32_t draft_full = 0;  // the previous draft() chain kept its whole depth (DraftSplit context)
    float* gdn_state = nullptr;                 // [36][48*128*128] (current; decode windows swap it with gdn_other)
    float* gdn_other = nullptr;                 // decode: the window's output state (S0 stays in gdn_state)
    float* gdn_base = nullptr;                  // the first GDN state buffer (graph key parity)
    std::uint16_t* gdn_conv = nullptr;          // [36][10240*4]
    std::uint16_t* ple_conv = nullptr;          // [10240*9]
    std::uint16_t* conv_before = nullptr;       // decode: [36][10240*4] window snapshot
    std::uint16_t* ple_before = nullptr;        // decode: [10240*9] window snapshot
    std::uint16_t* held = nullptr;              // h_{length-1}: wide row after layer 47 of the last committed row
    std::uint32_t ngram[2] = {0, 0};
    std::uint32_t ngram_before[2] = {0, 0};
    std::uint64_t length = 0;                   // session length (rows in the state)
    bool prefilling = false;                    // a prefill_chunk_async of this session is in flight
    // ---- open verify window
    bool window_open = false;
    std::uint32_t window_rows = 0;
    std::uint32_t window_offset = 0;            // first row of this session in the cohort window
    std::uint64_t window_position = 0;
    std::vector<std::uint32_t> window_tokens;
    std::vector<void*> allocations;      // fixed-size buffers (GDN/conv state, held row)
    std::vector<void*> row_allocations;  // position buffers, sized to `capacity`
    std::uint64_t capacity = 0;          // positions the row buffers hold (<= Config::max_positions; reserve_session)
    std::uint64_t bytes = 0;             // device bytes of all of the above
    std::unique_ptr<SessionImage> image; // the image prompt of this session's request (null: text)
    TapObserver* tap_observer = nullptr; // optional DFlash-2 tap observer (borrowed; null: no taps)
};

struct StateCopyStream {
    cudaStream_t stream = nullptr;
    ~StateCopyStream() { if (stream) cudaStreamDestroy(stream); }
};

// One session's rows of a block (prefill: one segment; cohort windows: one per session, concatenated).
struct Segment {
    SessionState* s;
    const std::uint32_t* tokens;   // host; tokens[0] is position p0
    std::uint64_t p0;
    std::uint32_t rows;
    std::uint32_t offset;          // first row in the block
};

// The routed MoE's failure words of every layer, accumulated (read only; the expert arithmetic is
// untouched). sticky[0] |= the CSR summary word 0 (a non-zero word makes the MoE skip every row of that layer, so the
// whole window is suspect); sticky[1 + r] |= row r's status bits (decode only, zero rows for a summary alone).
__global__ void moe_sticky_kernel(const std::uint32_t* summary, const std::uint32_t* status, std::uint32_t status_words,
                                  std::uint32_t rows, std::uint32_t* sticky) {
    const unsigned t = threadIdx.x;
    if (t == 0U) sticky[0] |= summary[0];
    for (unsigned r = t; r < rows; r += blockDim.x) sticky[1U + r] |= status[std::uint64_t{r} * status_words];
}

// NVTX ranges per op family in run_block / step_tail (profiling: STRIX_QRTX_NVTX=1). Unset: one cached flag test per
// range, no NVTX call. Ranges cover the host enqueue, so profile with STRIX_QRTX_GRAPHS=0 (a replayed window has none).
bool nvtx_on() {
    static const bool on = strix::envcfg::flag("STRIX_QRTX_NVTX", false);
    return on;
}

inline void nvtx_push(const char* name) { if (nvtx_on()) nvtxRangePushA(name); }
inline void nvtx_pop() { if (nvtx_on()) nvtxRangePop(); }
// Ranges of one run_block: whatever is still open when it unwinds (an exception mid-enqueue) is popped.
struct NvtxScope {
    int depth = 0;
    void push(const char* name) { if (nvtx_on()) { nvtxRangePushA(name); ++depth; } }
    void pop() { if (depth > 0) { nvtxRangePop(); --depth; } }
    ~NvtxScope() { while (depth > 0) pop(); }
};

struct StageProf {
    enum Id { kHc = 0, kPle, kDenseQkv, kGdn, kQsa, kDenseOut, kMoeRoute, kMoeShared, kMoeRouted, kCount };
    bool on = false;
    bool active_window = false;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr, ev_end = nullptr;
    int cur = -1;
    double ms[kCount]{};
    static bool enabled() {
        static const bool e = strix::envcfg::flag("STRIX_QRTX_STAGE_PROF", false);
        return e;
    }
    StageProf(cudaStream_t s, bool window, std::uint32_t rows) : on(enabled() && !window && rows >= 256U), stream(s) {
        if (on) {
            cudaEventCreate(&ev_start);
            cudaEventCreate(&ev_end);
        }
    }
    ~StageProf() {
        if (!on) return;
        double sum = 0;
        for (int i = 0; i < kCount; ++i) sum += ms[i];
        std::fprintf(stderr,
            "stage_prof: hc=%.2f ple=%.2f dense_qkv=%.2f gdn=%.2f qsa=%.2f dense_out=%.2f route=%.2f shared=%.2f moe=%.2f sum=%.2f ms\n",
            ms[kHc], ms[kPle], ms[kDenseQkv], ms[kGdn], ms[kQsa], ms[kDenseOut], ms[kMoeRoute], ms[kMoeShared], ms[kMoeRouted], sum);
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_end);
    }
    void begin(Id id) {
        if (!on) return;
        cur = static_cast<int>(id);
        cudaEventRecord(ev_start, stream);
    }
    void end() {
        if (!on || cur < 0) return;
        cudaEventRecord(ev_end, stream);
        cudaEventSynchronize(ev_end);
        float dt = 0.0F;
        cudaEventElapsedTime(&dt, ev_start, ev_end);
        ms[cur] += dt;
        cur = -1;
    }
};

// Graph descriptor table (STRIX_QRTX_GRAPH_TABLE, default on): one entry per cohort segment, written from pinned memory
// at the start of every replayed window, so a captured window reads the session's buffers (and its GDN parity) from here
// instead of baking pointers: one graph per rows-per-entry layout serves any sessions.
struct SegTable {
    float* gdn_state;            // S0 of the window (current)
    float* gdn_other;            // the window's output state
    std::uint16_t* gdn_conv;
    std::uint16_t* ple_conv;
    std::uint16_t* conv_before;  // window snapshots
    std::uint16_t* ple_before;
};
constexpr std::uint32_t kTableKey = 0xffffffffU;  // first word of a table-mode graph key (never a session id); multiseg: kTableKey - 1
constexpr std::uint32_t kModeKey = 0xfffffff0U;   // session-keyed graphs: (kModeKey, flags) pair at the end (never a session id)
constexpr std::uint32_t kLogitsKey = 0xfffffff1U; // table-mode suffix when want_logits requires the full head alongside a screened head

bool qrtx_screened_head_enabled() {
    static const bool on = strix::envcfg::flag("STRIX_QRTX_SCREENED_HEAD", false);
    return on;
}
unsigned qrtx_screened_head_bits() {
    static const unsigned bits = [] {
        constexpr unsigned table[] = {2U, 4U, 8U};
        return table[strix::env_choice("STRIX_QRTX_SCREENED_HEAD_BITS", 2U, {"2", "4", "8"})];
    }();
    return bits;
}

// dst = src (32-bit words), both read from table slots: the snapshot copies of a table-mode window.
__global__ void copy_slot_kernel(std::uint16_t* const* src_slot, std::uint16_t* const* dst_slot, std::uint64_t words) {
    const auto* src = reinterpret_cast<const std::uint32_t*>(*src_slot);
    auto* dst = reinterpret_cast<std::uint32_t*>(*dst_slot);
    for (std::uint64_t i = blockIdx.x * std::uint64_t{blockDim.x} + threadIdx.x; i < words; i += std::uint64_t{gridDim.x} * blockDim.x)
        dst[i] = src[i];
}

// Everything one block computation (run_block + its prefill tail) reads or writes besides the session state and the
// weights: the stream it is enqueued on, the row capacity and every activation / scratch / staging buffer. Impl derives
// from it; a second set (enable_prefill_overlap) is swapped in while a prefill chunk is enqueued on its own stream, so a
// chunk computing concurrently with a decode window shares no buffer with it.
struct BlockFields {
    cudaStream_t stream = nullptr;
    std::uint32_t cap = 0;                     // rows per block (padded capacity)
    float* final_wide_f32 = nullptr;
    float *wide_a_f32 = nullptr, *wide_b_f32 = nullptr, *router_f32 = nullptr;
    std::uint16_t* final_wide = nullptr;       // wide rows after the last layer of the last run_block
    std::uint32_t* ids = nullptr;
    std::uint16_t *emb = nullptr, *wide_a = nullptr, *wide_b = nullptr, *hidden = nullptr, *step_out = nullptr;
    float *injection = nullptr, *normalized = nullptr;
    std::int8_t* codes = nullptr;
    float* deltas = nullptr;
    float* gdn_rows = nullptr;
    void* gdn_scratch = nullptr;
    float *q_gate = nullptr, *qk = nullptr, *qv = nullptr, *index_q = nullptr, *index_k = nullptr, *attn_out = nullptr;
    qsa::Workspace qws{};
    float* logits = nullptr;
    std::uint32_t* routes = nullptr;
    float* route_w = nullptr;
    std::uint16_t *shared_out = nullptr, *routed_out = nullptr, *combined = nullptr;
    float* shared_ws = nullptr;
    // routed MoE per-row buffers
    std::int32_t* moe_sums = nullptr;
    std::uint32_t* moe_status = nullptr;
    float *moe_acc = nullptr, *moe_ddeltas = nullptr, *moe_raw = nullptr;
    std::int8_t *moe_codes = nullptr, *moe_dcodes = nullptr;
    float* moe_deltas = nullptr;
    std::int32_t* moe_dsums = nullptr;
    float* moe_inter = nullptr;                // native path: FP32 h per (row, slot)
    moe::Csr csr{};
    std::uint16_t* tap = nullptr;              // wide rows after layer 47 (MTP)
    // A prefill block keeps its layer-47 rows after the first window_stride rows, where the decode windows put theirs
    // (run_block, window ? tap : block_tap()): no window overwrites a block's rows, so a deferred MTP call
    // (Config::defer_prompt_mtp) still reads them after the first verify windows.
    // PLE rows
    std::uint64_t* ple_ids_host = nullptr;     // pinned [cap][16] (host hashing; graph memcpy source in decode)
    std::uint64_t* ple_ids = nullptr;
    std::uint16_t* ple_rows = nullptr;
    float *ple_keys = nullptr, *ple_values = nullptr, *ple_gates = nullptr;
    std::uint32_t* ple_status = nullptr;
    // MTP predictor cache rows
    void* mtp_ws = nullptr;
    std::uint32_t* mtp_next = nullptr;
    std::uint32_t* mtp_status = nullptr;
    std::uint32_t* next_pinned = nullptr;      // pinned [cap]: next tokens of prefill_chunk's MTP pairs (no pageable copy)
    std::uint32_t* tok_pinned = nullptr;       // pinned [cap]: prefill_chunk's block tokens
    std::vector<std::uint32_t> next_host;
};

}  // namespace

struct Prefill::Impl : BlockFields {
    explicit Impl(const qx::ModelGeometry& model)
        : geometry(model), allocated_prefill(model.layers) {}

    const DriverGeometry geometry;
    std::uint16_t* block_tap() const { return tap + qmd::block_tap_first_row(window_stride) * geometry.model.expanded(); }
    Config cfg;
    std::uint32_t window_stride = cohort_plan::kMaxWindowRows;
    qwen_route::Policy route_policy;
    // Stored element and rounding cadence of the GDN recurrent matrices (STRIX_RECURRENT_STATE /
    // STRIX_RECURRENT_STATE_ACCUM, resolved once in the constructor or frozen by qwen_options::resolve). gdn_state /
    // gdn_other keep their float* type but hold 2-byte elements for f16 / bf16: state_layer_floats = float-sized units of one
    // layer's matrix (kMatrixFloats for f32, half of it for 16-bit; kMatrixFloats is even).
    RecurrentStateType state_type = RecurrentStateType::f32;
    RecurrentStateCadence state_cadence = RecurrentStateCadence::row;
    std::uint64_t state_layer_floats = gdn::kMatrixFloats;
    [[nodiscard]] std::uint64_t state_bytes(std::uint64_t layers) const {
        return recurrent_state_bytes(layers * gdn::kMatrixFloats, state_type);
    }
    // row cadence (FAST): narrow in-register after every row (schedule-independent & prefix-cache-invariant across
    // prefill, decode, verify and commit replay); window cadence (TURBO): FP32 register carry, single RNE narrow on store.
    [[nodiscard]] gdn::Tuning gdn_tuning() const {
        return gdn::Tuning{4, state_type, recurrent_state_rounds_each_row(state_type, state_cadence)};
    }
    std::uint64_t snapshot_binding = qwen_route::new_engine_binding();
    cudaStream_t copy_stream = nullptr;                    // release_by_layer: per-layer D2H
    cudaStream_t side_stream = nullptr;                    // decode: the shared expert beside the routed MoE
    cudaEvent_t side_fork = nullptr, side_join = nullptr;
    std::vector<cudaEvent_t> layer_done, copy_done;        // [kLayers]
    std::function<void(std::uint32_t)> after_layer;        // called (host) after layer l's launches of a block
    am::Tables tables{};
    qsa::RopeTable* rope = nullptr;
    // Image prompts live on their sessions (SessionImage). A segment whose first row is below its session's boundary
    // reads that session's splice and gathered table; such a segment is alone in its block (run_block refuses others),
    // so a block reads one table. Graphs never capture it (verify_cohort runs such windows eager), so every captured
    // graph keeps the native table.
    [[nodiscard]] static const SessionImage* image_below(const Segment& seg) noexcept {
        const SessionImage* im = seg.s->image.get();
        return im && seg.p0 < im->boundary() ? im : nullptr;
    }
    struct RopeRowsBlock {
        Impl& m;
        qsa::RopeTable* native;
        RopeRowsBlock(Impl& impl, const Segment* seg, std::uint32_t count) : m(impl), native(impl.rope) {
            for (std::uint32_t i = 0; i < count; ++i) {
                const SessionImage* im = seg[i].s->image.get();
                if (im && im->rope && seg[i].p0 < im->rope_until) { m.rope = im->rope; break; }
            }
        }
        ~RopeRowsBlock() { m.rope = native; }
    };
    [[nodiscard]] static bool image_window(const Segment* seg, std::uint32_t count) noexcept {
        for (std::uint32_t i = 0; i < count; ++i)
            if (image_below(seg[i])) return true;
        return false;
    }
    SessionImage& session_image(SessionState& s) {
        if (!s.image) s.image = std::make_unique<SessionImage>();
        return *s.image;
    }
    weight::WeightMap source_weights;
    std::vector<weight::LegacyConversion> source_conversions;
    weight::TensorLaunchPlans qsa_output_weight_plans;
    gguf::FileInfo info;                       // tensors of every part, with the types as stored on the device
    std::string ple_part;                      // the part holding per_layer_token_embd
    bool native_experts = false;               // some layer's experts need the native MoE path
    weight_pack::Admission admission;          // the declared weight pack the file is (strix/qwen_weight_packs.hpp)
    Weights w;
    std::vector<hc::HcPacked> hc_attn, hc_ffn;  // per layer
    struct LayerPtrs {
        void* p[kLayerTensors]{};
        std::uint32_t gate_type = 0, down_type = 0;
        QsaOutputLaunch qsa_output = &dn::quantize_project;
    };
    std::vector<LayerPtrs> lw;                 // [kLayers]
    hc::HcPacked hc_out{};                     // final hyper mix (decode)
    float* head_logits = nullptr;              // decode: [cap][vocab]
    std::uint32_t* argmax_dev = nullptr;       // decode: [8]
    std::unique_ptr<strix::cuda::core::head_screened::ResidentQ8Screen> target_screen;
    float* target_screen_x = nullptr;          // decode: [max_lanes][hidden] FP32 activations for target_screen
    // ---- decode window (rollback of a partial accept); the window scratch below holds the rows of every session of the
    // open cohort window (session i at its window_offset) until commit_cohort.
    bool window = false;                       // run_block in window mode (GDN rows kept per layer, split state)
    Config::Forms executed_forms;
    int hc_inject_exp = 0;                     // hc_mma FP16 inject operand exponent (upload_model admission; qwen_hc_fp16_range.hpp)
    bool executed_moe_route_bf16 = false;
    bool cohort_open = false;
    std::vector<SessionState*> cohort;         // the sessions of the open window, in cohort order
    float* win_rows = nullptr;                 // [36][8][gdn_stride]
    float* win_raw = nullptr;                  // [36][8][10240] conv inputs
    // ---- decode step graphs: 13 segments per cohort layout (session, rows, GDN buffer parity per entry); the 12
    // position-dependent QSA attention cores run between them as ordinary launches, per session (STRIX_QRTX_GRAPHS=0:
    // everything eager). LRU-capped.
    struct StepGraph { std::vector<cudaGraphExec_t> seg; std::uint64_t used = 0; };
    using GraphKey = std::vector<std::uint32_t>;
    std::map<GraphKey, StepGraph> graphs;
    std::map<GraphKey, std::uint32_t> warmed;      // eager runs per key before capture (lazy attributes, once flags)
    std::function<void(std::uint32_t)> qsa_cut;    // capture: called at each QSA core instead of launching it
    bool use_graphs = true;
    // Tiered expert residency (null = fully resident: today's route, nothing below is touched)
    ResidencyPlan plan;
    std::unique_ptr<QwenTier> tier;
    std::uint32_t tier_prefill_failure = 0;       // sticky until engine destruction
    std::uint32_t* tier_routes = nullptr;          // tiered: slot routes [cap][kTopK] the routed kernels read
    std::uint64_t engine_bytes = 0;                // device bytes held once loaded (measured)
    void tier_step_end(std::uint64_t filled);      // drains the step with its counts, then planner + expert moves;
                                                   // filled = highest position written (receipt: context filled)
    std::FILE* trace_file = nullptr;               // Config::expert_trace (diagnostic)
    std::uint32_t* trace_host = nullptr;          // pinned [layer][rows][top_k]
    std::uint32_t trace_cap = 0, trace_step = 0;
    ~Impl() {
        if (stream && (commit_tail.pending || mtp_inflight)) (void)cudaStreamSynchronize(stream);
        if (trace_file) std::fclose(trace_file);
        if (trace_host) cudaFreeHost(trace_host);
        if (mtp_stash) cudaFree(mtp_stash);
        if (mtp_stash_next) cudaFree(mtp_stash_next);
        if (gdn_replay) cudaFree(gdn_replay);
        if (gdn_replay_pinned) cudaFreeHost(gdn_replay_pinned);
        if (target_screen_x) cudaFree(target_screen_x);
        if (draft_screen_x) cudaFree(draft_screen_x);
        if (draft_sel_pinned) cudaFreeHost(draft_sel_pinned);
        if (bd_token_pinned) cudaFreeHost(bd_token_pinned);
        if (bd_sel_pinned) cudaFreeHost(bd_sel_pinned);
        if (teacher_next_pinned) cudaFreeHost(teacher_next_pinned);
        if (tap_pos_dev) cudaFree(tap_pos_dev);
        if (tap_pos_pinned) cudaFreeHost(tap_pos_pinned);
    }
    std::size_t graph_cap = 512;                   // layouts up to 16 rows (C8 with 1-draft windows: 256)
    std::uint64_t graph_clock = 0, graph_captures = 0, graph_replays = 0, graph_evictions = 0, eager_windows = 0;
    // Routed-MoE window rows receipt (moe_rows_policy): 9..15-row windows counted at verify_cohort.
    std::uint64_t moe_real_row_windows = 0, moe_padding_rows_skipped = 0, moe_padded_windows = 0;
    void drop_graph(std::map<GraphKey, StepGraph>::iterator it);
    std::uint32_t* ids_pinned = nullptr;           // [8] window tokens (graph memcpy source)
    std::uint32_t* argmax_pinned = nullptr;        // [8]
    std::uint32_t* moe_sticky = nullptr;           // decode: [1 + 8] MoE failure words of the window (moe_sticky_kernel)
    std::uint32_t* moe_sticky_pinned = nullptr;    // [1 + 8]
    SegTable* seg_table = nullptr;                 // decode: device [8] (graph descriptor table)
    SegTable* seg_table_pinned = nullptr;          // [8] host source of the table copy captured in the window prologue
    std::uint64_t* tap_pos_dev = nullptr;          // decode: device [1] live window position for graph-captured LiveTap
    std::uint64_t* tap_pos_pinned = nullptr;       // pinned [1] host source of tap_pos_dev copy in window_prologue
    bool window_has_taps = false;                  // active verify window has a session with a tap_observer
    void replay_taps(const Segment& seg);          // host ledger update before replaying a graph-captured tap window
    void tap_begin_sequence(SessionState& s, std::uint64_t prompt_rows) noexcept {
        if (!s.tap_observer) return;
        warmed.clear();
        s.tap_observer->begin_sequence(prompt_rows);
    }
    gdn::ReplayWindow* gdn_replay = nullptr;
    gdn::ReplayWindow* gdn_replay_pinned = nullptr;
    bool uses_gdn_replay(const Segment* seg, std::uint32_t count) const noexcept {
        // recur_decode.cu stores pending_matrix after every row (row cadence); window cadence uses launch_core_split
        // (recurrence_dec_kernel) which keeps FP32 state in registers across the window and narrows once on store.
        return gdn_replay && count == 1 && seg[0].rows <= gdn::kMaxReplayRows &&
               !(state_type != RecurrentStateType::f32 && state_cadence == RecurrentStateCadence::window);
    }
    bool graph_table = true;                       // STRIX_QRTX_GRAPH_TABLE=0: graphs bake session pointers (keyed by session)
    bool table_mode = false;                       // run_block / window_prologue emit table-relative launches (capture)
    void qsa_core(std::uint32_t l, const Segment& seg);
    // ---- QSA inside the step graph (STRIX_QRTX_QSA_GRAPH, default on): the captured cores read their segment maps from a
    // device table that the replay writes first (one graph per window, no cuts); same kernels and order as qsa_layer.
    // Maps [0, 12) = the window's QSA layers, [12, 12 + 7) = the draft chain's steps.
    qsa::ReplaySegmentMap* qsa_maps = nullptr;           // device [QSA layers + kMaxStepRows]
    qsa::ReplaySegmentMap* qsa_maps_pinned = nullptr;    // host source of the captured copy
    bool qsa_graph = true;
    const qsa::MultiShape* qsa_dev_shape = nullptr;  // capture: run_block emits qsa_layer_dev with this shape
    qsa::LayerWeights qsa_weights(std::uint32_t l) const;
    void qsa_layer_dev(std::uint32_t l, const Segment* seg, std::uint32_t count);
    void qsa_replay_maps(const Segment* seg, std::uint32_t count);  // host maps of the 12 layers + pooled-valid counts
    // every segment's QSA core of layer l: one launch per step across the segments (multiseg, >= 2 segments), else per segment
    void qsa_layer(std::uint32_t l, const Segment* seg, std::uint32_t count);
    bool multiseg = true;                          // STRIX_QRTX_MULTISEG=0: GDN/QSA cores launched per session
    void window_prologue(const Segment* seg, std::uint32_t count);
    void step_tail(std::uint32_t rows, bool want_logits = false);
    void commit_one(SessionState& s, std::uint32_t keep);
    void undo_one(SessionState& s);
    void poison(SessionState& s) noexcept;
    // ---- sessions
    std::map<SessionId, std::unique_ptr<SessionState>> sessions;
    SessionId next_session = 0;
    SessionState& session(SessionId id) const {
        const auto it = sessions.find(id);
        if (it == sessions.end()) throw std::invalid_argument("unknown decode session " + std::to_string(id));
        return *it->second;
    }
    SessionState& new_session(std::uint64_t positions);
    void alloc_rows(SessionState& s, std::uint64_t positions);
    void drop_session_graphs(SessionId id);
    [[nodiscard]] std::uint64_t rows_bytes_at(std::uint64_t positions) const;
    [[nodiscard]] std::uint64_t fixed_session_bytes() const;
    // ---- MTP draft chain (decode + sidecar)
    hc::HcPacked mtp_hc_attn{}, mtp_hc_ffn{}, mtp_hc_head{};
    float *mtp_attn_inject = nullptr, *mtp_ffn_inject = nullptr;   // F32 [4][10240] (sidecar Q8_0 widened)
    void* draft_head = nullptr;                // Q8_0 rows of output.weight over the draft vocabulary
    std::uint32_t* draft_ids = nullptr;
    std::uint32_t draft_vocab = 0;
    float* draft_logits = nullptr;
    std::unique_ptr<strix::cuda::core::head_screened::ResidentQ8Screen> draft_screen;
    float* draft_screen_x = nullptr;           // draft: [kMaxStepRows][hidden] FP32 activations for draft_screen
    float* draft_scratch = nullptr;            // routed experts [10][640]
    std::uint16_t* draft_wide = nullptr;       // [3][10240]
    std::uint32_t* draft_token = nullptr;      // device word: the token the next draft step embeds
    std::uint32_t* draft_sel = nullptr;        // device [8][2] token, probability
    std::uint32_t* draft_sel_pinned = nullptr; // pinned [8][2] D2H target (avoids pageable D2H sync/bounce)
    // draft chain graphs (STRIX_QRTX_DRAFT_GRAPH, default on): one graph per (session buffers, depth); positions, the pending
    // token and the QSA maps (qsa_maps[12 + k]) are copied from pinned memory at the start of every replay
    using DraftKey = std::array<std::uintptr_t, 5>;
    struct DraftGraph { cudaGraphExec_t exec = nullptr; std::uint64_t used = 0; };
    std::map<DraftKey, DraftGraph> draft_graphs;
    std::map<DraftKey, std::uint32_t> draft_warmed;
    bool draft_graph = true;
    // Config::decode, STRIX_QRTX_COMMIT_ASYNC=1: commit_cohort returns without synchronising; the host's between-step
    // work overlaps the commit's device tail (shared protocol strix/spec/commit_tail.hpp; launches and order unchanged)
    strix::spec::CommitTail commit_tail;
    std::uint64_t* draft_pos = nullptr;         // device [8]
    std::uint64_t* draft_pos_pinned = nullptr;  // [8] + the pending token word after them
    std::uint64_t draft_captures = 0, draft_replays = 0;
    // Draft chain in graph segments [0, b1) [b1, b2) ... (rtxmax3; shared chooser strix/mtp_draft_split.hpp): a segment runs
    // only when no draft before it fell below min_p. STRIX_QRTX_DRAFT_SPLIT: unset/auto, 0 = one segment, N = fixed first
    // segment; STRIX_QRTX_DRAFT_SEGMENTS: segment cap (unset = depth, 2 = the single split).
    strix::mtp::DraftSplit draft_split{strix::mtp::DraftSplit::mode_from_env("STRIX_QRTX_DRAFT_SPLIT"), 0.25, 8,
                                       strix::mtp::DraftSplit::segments_from_env("STRIX_QRTX_DRAFT_SEGMENTS")};
    std::uint64_t draft_split_runs = 0, draft_second_runs = 0, draft_ns = 0;  // draft_ns: host wall of draft() chains
    // batched draft chains (draft_cohort): row j = the j-th chain by descending depth
    std::uint16_t* bd_wide = nullptr;          // [3][8][10240] attention / mlp / source wide rows
    std::uint16_t* bd_fused = nullptr;         // [8][10240] input-fusion rows
    float* bd_logits = nullptr;                // [8][draft_vocab]
    std::uint32_t* bd_token = nullptr;         // [8] the token each chain's next step embeds
    std::uint32_t* bd_token_pinned = nullptr;  // pinned [8] H2D staging for draft_cohort
    std::uint32_t* bd_sel = nullptr;           // [8 chains][8 steps][2]
    std::uint32_t* bd_sel_pinned = nullptr;    // pinned [8][8][2] D2H staging for draft_cohort
    std::uint16_t* teacher_hidden = nullptr;   // [9][10240]
    std::uint32_t* teacher_next = nullptr;     // [9]
    std::uint32_t* teacher_next_pinned = nullptr; // pinned [window_stride] H2D staging for async commit_one
    void upload_draft();
    pm::MtpWeights mtp_weights() const {
        pm::MtpWeights mwts{};
        mwts.token_embd = w.get("token_embd.weight");
        mwts.vocab = geometry.model.vocab;
        mwts.enorm = static_cast<const float*>(mw.get(geometry.mtp_name("nextn.enorm.weight")));
        mwts.hnorm = static_cast<const float*>(mw.get(geometry.mtp_name("nextn.hnorm.weight")));
        mwts.eh_q4 = mtp_eh_q4;
        mwts.hc_norm = static_cast<const float*>(mw.get(geometry.mtp_name("hc_attn_norm.weight")));
        mwts.hc_down = mw.get(geometry.mtp_name("hc_attn_down.weight"));
        mwts.hc_up = mw.get(geometry.mtp_name("hc_attn_up.weight"));
        mwts.index_k = static_cast<const std::uint16_t*>(mw.get(geometry.mtp_name("indexer.k_proj.weight")));
        mwts.k = mw.get(geometry.mtp_name("attn_k.weight"));
        mwts.v = mw.get(geometry.mtp_name("attn_v.weight"));
        mwts.k_norm = static_cast<const float*>(mw.get(geometry.mtp_name("attn_k_norm.weight")));
        mwts.rope_cs = reinterpret_cast<const float*>(rope);
        mwts.rope_positions = cfg.max_positions;
        return mwts;
    }
    std::vector<void*> hc_storage;
    std::uint64_t gdn_stride = 0;

    // ---- PLE (one-based layer 2): table in mapped pinned host memory (or VRAM via STRIX_QRTX_PLE_VRAM), gathered on the device
    std::uint8_t* ple_table_host = nullptr;
    const std::uint8_t* ple_table_dev = nullptr;
    std::uint8_t* ple_table_vram = nullptr;
    std::uint64_t ple_table_rows = 0;
    std::uint32_t ple_table_type = 0;
    pm::PleHistoryHashContract ple_contract{};

    // ---- MTP predictor cache rows (sidecar)
    bool mtp = false;
    Weights mw;                    // sidecar tensors on the device
    void* mtp_eh_q4 = nullptr;

    // ---- host staging of the exported state (pinned)
    std::uint8_t* host = nullptr;
    std::uint64_t host_bytes = 0;

    std::string describe;
    // TURBO onfly (Config::turbo_onfly_nvfp4): NVFP4 images of the dense Q8_0 roles, registered with qwen_dense.
    // Process lifetime, like the uploaded model weights.
    std::uint32_t onfly_tensors = 0;
    std::uint64_t onfly_source_bytes = 0, onfly_image_bytes = 0;
    double onfly_seconds = 0;
    void convert_onfly();
#ifdef STRIX_QWEN_CUDA_DENSE_CORE
    dn::DecodeTiles dense_tiles;
    void pack_dense_tiles();
#endif
    struct FreeOnfly {
        void operator()(void* p) const { if (p) (void)cudaFree(p); }
    };
    std::vector<std::unique_ptr<void, FreeOnfly>> onfly_allocations;
    dn::OnflyImages prefill_lowbit_images, decode_onfly_images;
    std::vector<lowprec::PrefillProjectionSelection> allocated_prefill;
    bool prefill_lowbit_int8 = false;
    std::string block_fit_note;  // "8192->6144 rows (reserve 512 MiB)" when the block fit reduced the capacity
    std::uint32_t transcoded = 0;              // tensors transcoded at load
    StateCopyStream state_copy;
    cudaStream_t state_copy_stream(SessionState& s) {
        if (s.window_open || s.prefilling || cohort_open)
            throw std::logic_error("state copy with an open window or chunk in flight");
        if (!state_copy.stream)
            ck(cudaStreamCreateWithFlags(&state_copy.stream, cudaStreamNonBlocking), "state copy stream");
        mtp_on(qmd::Use::read_rows, s);  // the rows a copy reads are complete (an import drops them first)
        ck(cudaStreamSynchronize(stream), "state copy producer");
        commit_tail.synced();
        mtp_inflight = false;
        return state_copy.stream;
    }
    void copy_rows(SessionState& s, std::uint64_t first, std::uint64_t count, void* data, bool importing, bool target_only = false);
    void copy_fixed(SessionState& s, void* data, bool importing);

    void upload_model();
    void upload_ple();
    void upload_mtp();
    void allocate();
    void allocate_block(std::uint32_t rows, std::uint32_t qsa_chunk, bool engine_set);
    void allocate_fitted_block();
    static void free_block(BlockFields& b) noexcept;
    int stream_priority_high = 0, stream_priority_low = 0;  // cudaDeviceGetStreamPriorityRange (greatest, least)
    // ---- prefill overlap: a second BlockFields set (own stream and scratch) for prefill chunks enqueued while decode
    // windows run on the main stream
    std::unique_ptr<BlockFields> pre;
    cudaEvent_t pre_start = nullptr, pre_end = nullptr;
    SessionState* pre_session = nullptr;       // the session whose chunk is in flight (prefill_wait)
    std::uint64_t pre_length = 0;
    void prefill_reset(SessionState& S, std::uint64_t position);
    void prefill_draft(const Segment& seg, std::span<const std::uint32_t> tokens, std::uint64_t position, bool defer_mtp);
    std::uint32_t prefill_enqueue(SessionState& S, const std::vector<std::uint32_t>& tokens, std::uint64_t position,
                                  std::uint64_t from, std::uint32_t max_rows, bool defer_mtp = false);
    // Config::defer_prompt_mtp: the MTP rows of the engine set's last prompt block, not yet launched. The call reads the
    // engine set's block_tap() rows [0, count) and mtp_next [0, count); both stay intact until the next prefill block on
    // the engine set, which settles first. One record: the block buffers hold one block.
    // The earlier blocks of the same prompt are deferred too when the stash holds them (qmd::stash_block): `stashed` lists
    // their calls in block order, inputs in mtp_stash rows [row, row + count) and mtp_stash_next; the next block of the
    // same prompt keeps them pending (it rewrites the block buffers, not the stash).
    struct StashedMtp {
        std::uint64_t first = 0;   // position of the first pair
        std::uint32_t count = 0;   // pairs
        std::uint64_t row = 0;     // first stash row
        bool mma = false;
    };
    struct DeferredMtp {
        SessionState* session = nullptr;
        std::uint64_t first = 0;   // position of the first pair
        std::uint32_t count = 0;   // pairs
        bool mma = false;          // Config::forms.mtp_mma at the block
        bool in_block = false;     // the last block's call (reads block_tap() / mtp_next) is recorded
        std::vector<StashedMtp> stashed;
        std::uint64_t stashed_rows() const { return stashed.empty() ? 0U : stashed.back().row + stashed.back().count; }
    };
    DeferredMtp mtp_defer{};
    std::uint16_t* mtp_stash = nullptr;        // [mtp_stash_rows][kWide] tap rows of stashed blocks
    std::uint32_t* mtp_stash_next = nullptr;   // [mtp_stash_rows] their next tokens
    std::uint64_t mtp_stash_rows = 0;
    bool mtp_inflight = false;     // a settled call may still run on `stream` (verify_cohort waits for it)
    // Launches the deferred calls on `stream`, the identical calls the blocks would have made (stashed ones first, in
    // block order). Never while a prefill set is swapped in (the record names the engine set's buffers).
    void mtp_settle();
    // Grows the stash (only with no stashed call pending) to `rows` if the card has room; false: the caller runs inline.
    bool mtp_stash_reserve(std::uint64_t rows);
    // The policy of include/strix/cuda/qwen_mtp_defer.hpp for a use of session `target`.
    void mtp_on(qmd::Use use, const SessionState& target, bool fresh = false) {
        switch (qmd::on_use(mtp_defer.session != nullptr, mtp_defer.session == &target, use, fresh, mtp_defer.in_block)) {
        case qmd::Action::settle: mtp_settle(); break;
        case qmd::Action::drop: mtp_defer = {}; break;
        case qmd::Action::none: break;
        }
    }
    // The block's segments (one per session, rows concatenated). pad: rows of the row-independent steps (>= total rows).
    void run_block(const Segment* seg, std::uint32_t count, std::uint32_t pad);
};

// This method only admits metadata and uploads weights on the host; it contains
// no device definitions. CUDA 13.0's Linux device front end crashes
// while parsing its host-only C++ body, although the host pass accepts it. Keep
// the definition in the host pass, with the same flags and implementation.
#if !defined(__CUDA_ARCH__)
void Prefill::Impl::upload_model() {
    const bool pack_dense = strix::envcfg::flag("STRIX_QRTX_NVFP4_DENSE", false);
    if (pack_dense) {
#ifdef STRIX_QWEN_CUDA_DENSE_CORE
        if (!cc::nvfp4_supported())
            throw std::runtime_error("Qwen NVFP4 dense requires a matching native image and device");
#else
        throw std::runtime_error("Qwen NVFP4 dense requires STRIX_CUDA_CORE=ON");
#endif
    }
    // Retain admission of the original merged headers. `info` below describes device storage after transcode.
    if (!admission.pack)
        admission = qwen_packs::admit_model(cfg.model_gguf,qwen_packs::expert_arithmetic_name(cfg.expert_arithmetic));
    if(cfg.expert_arithmetic!=qwen_packs::ExpertArithmetic::incumbent && cfg.forms.moe_mma)
        throw std::invalid_argument("explicit GSQ expert arithmetic: single-chain moe_mma composition unqualified");
    if (!admission.pack) throw std::runtime_error("Qwen weight pack not admitted: " + admission.reason);
    // A PLE projection label (Qwen4 --ple-proj-q8) is held by the file once admitted; the shared tier rule decides the
    // profile (turbo_namespace is non-empty exactly under the TURBO profile). The stored Q8_0 projections load as they
    // are (transcode_target: type 8 is native).
    if (const auto ple_projection = qwen_packs::read_model_ple_projection_label(cfg.model_gguf); ple_projection.labelled) {
        if (const auto refusal = qwen_packs::ple_projection_refusal(ple_projection, {!cfg.turbo_namespace.empty(), false});
            !refusal.empty())
            throw std::invalid_argument(refusal);
        std::fprintf(stderr, "%s\n", ple_projection.line().c_str());
    }
    if (cfg.expert_narrow) {  // per-regime experts: the arithmetic outside the regime must be admitted for this pack too
        const auto narrow = qwen_packs::admit_model(cfg.model_gguf, qwen_packs::expert_arithmetic_name(*cfg.expert_narrow));
        if (!narrow.pack) throw std::runtime_error("Qwen weight pack not admitted outside the expert_turbo regime: " + narrow.reason);
    }
    constexpr std::uint64_t kChunk = std::uint64_t{256} << 20;
    std::uint8_t* staging[2] = {nullptr, nullptr};
    ck(cudaMallocHost(&staging[0], kChunk), "pinned staging");
    ck(cudaMallocHost(&staging[1], kChunk), "pinned staging");
    cudaEvent_t done[2];
    ck(cudaEventCreate(&done[0]), "event");
    ck(cudaEventCreate(&done[1]), "event");
    ck(cudaEventRecord(done[0], stream), "event");
    ck(cudaEventRecord(done[1], stream), "event");
    int slot = 0;
    void* scratch = nullptr;  // raw bytes of a tensor that is transcoded on the device
    std::uint64_t scratch_bytes = 0;
    // Load phase split (host wall time; printed with STRIX_STARTUP_MARKERS=1): header/index, device allocation,
    // file read (fread), waits for a staging slot (upload or transcode behind), final drain. Timing only.
    double index_s = 0, alloc_s = 0, read_s = 0, wait_s = 0;
    std::uint64_t read_bytes = 0;
    const auto since = [](Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); };
    const auto load_begin = Clock::now();
    for (const auto& part : model_parts(cfg.model_gguf)) {
    auto mark = Clock::now();
    const auto pinfo = read_gguf_split(part, model_parts(cfg.model_gguf).front());
    qx::validate_model_geometry(pinfo, geometry.model);
    std::shared_ptr<const weight::Source> owner;
    auto admission = weight::open_source(part,owner);
    weight::TensorIndex indexed;
    if (admission) admission = weight::index_gguf(pinfo,owner,indexed);
    weight::WeightMap admitted;
    if (admission) admission = weight::bind_qwen(indexed,admitted);
    if (!admission) throw std::runtime_error("Qwen weight admission: " + admission.detail);
    weight::TensorLaunchPlans part_plans;
    if (!cfg.turbo_onfly_nvfp4) {
        const auto status = weight::resolve_qwen_qsa_outputs(indexed, admitted, weight::Backend::cuda,
            kDenseA8ImmaKernel, part_plans);
        if (!status) throw std::runtime_error("Qwen QSA output weight plan: " + status.detail);
    }
    source_weights.insert(source_weights.end(),admitted.begin(),admitted.end());
    std::FILE* f = std::fopen(part.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + part);
    index_s += since(mark);
    for (auto t : pinfo.tensors) {
        if (t.name.rfind("per_layer_token_embd", 0) == 0) { ple_part = part; info.tensors.push_back(t); continue; }  // PLE (host)
        if (t.name == "output.weight" && !cfg.decode) { info.tensors.push_back(t); continue; }                  // head (node)
        if (tier && t.name.find("_exps.") != std::string::npos) { info.tensors.push_back(t); continue; }        // tiered: host-mapped
        const auto planned_output = part_plans.find(t.name);
        const bool resolved = planned_output != part_plans.end();
        const auto payload = resolved ? planned_output->second.payload : weight::ByteRange{t.absolute_offset, t.byte_size};
        if (resolved && (planned_output->second.launch.selected.strategy != weight::Strategy::native ||
                         payload.offset != t.absolute_offset || payload.bytes != t.byte_size))
            throw std::logic_error("QSA output upload differs from the resolved native weight plan");
        const Target target = resolved ? Target::native : transcode_target(t);
        if (target != Target::native) source_conversions.push_back({std::find_if(indexed.tensors.begin(),indexed.tensors.end(),[&](const auto& raw){return raw.name==t.name;})->id,
            target == Target::q8_0 ? weight::FormatId{"gguf.q8_0",1} : weight::FormatId{"plain.f32",1},
            target == Target::q8_0 ? "legacy.qwen.cuda.amax127-f16-roundf@1" : "legacy.qwen.cuda.decode-f32@1"});
        if (target != Target::native && !transcode::supported(t.ggml_type))
            throw std::runtime_error("no decoder for " + t.name + " type " + std::to_string(t.ggml_type));
        void* raw = nullptr;
        mark = Clock::now();
        if (target == Target::native) raw = dev_alloc<std::uint8_t>(payload.bytes, t.name.c_str());
        else {
            if (scratch_bytes < t.byte_size) {
                ck(cudaStreamSynchronize(stream), "scratch reuse");
                if (scratch) cudaFree(scratch);
                tiered::require_budget(t.byte_size, "transcode scratch");
                strix::cuda::require_vram(t.byte_size, "transcode scratch");
                ck(cudaMalloc(&scratch, t.byte_size), "transcode scratch");
                scratch_bytes = t.byte_size;
            }
            raw = scratch;
        }
        alloc_s += since(mark);
        _fseeki64(f, static_cast<long long>(payload.offset), SEEK_SET);
        for (std::uint64_t off = 0; off < payload.bytes; off += kChunk) {
            const auto n = std::min(kChunk, payload.bytes - off);
            mark = Clock::now();
            ck(cudaEventSynchronize(done[slot]), "staging reuse");
            wait_s += since(mark);
            mark = Clock::now();
            if (std::fread(staging[slot], 1, static_cast<std::size_t>(n), f) != n) throw std::runtime_error("short read " + t.name);
            read_s += since(mark);
            read_bytes += n;
            ck(cudaMemcpyAsync(static_cast<std::uint8_t*>(raw) + off, staging[slot], n, cudaMemcpyHostToDevice, stream), "upload");
            ck(cudaEventRecord(done[slot], stream), "event");
            slot ^= 1;
        }
        void* d = raw;
        if (target != Target::native) {
            const auto elements = elements_of(t);
            if (target == Target::q8_0) {
                const auto bytes = transcode::q8_0_bytes(elements);
                d = dev_alloc<std::uint8_t>(bytes, t.name.c_str());
                transcode::to_q8_0(raw, t.ggml_type, elements, d, stream);
                t.ggml_type = 8;
                t.byte_size = bytes;
            } else {
                d = dev_alloc<float>(elements, t.name.c_str());
                transcode::to_f32(raw, t.ggml_type, elements, static_cast<float*>(d), stream);
                t.ggml_type = 0;
                t.byte_size = elements * 4;
            }
            transcoded += 1;
        }
        w.tensors[t.name] = d;
        w.bytes += t.byte_size;
        info.tensors.push_back(t);
    }
    std::fclose(f);
    qsa_output_weight_plans.merge(part_plans);
    if (!part_plans.empty()) throw std::runtime_error("duplicate QSA output weight across GGUF parts");
    }
    const auto drain_begin = Clock::now();
    ck(cudaStreamSynchronize(stream), "upload sync");
    if (startup::enabled())
        std::fprintf(stderr, "strix-load-phases backend=cuda loader=qwen_upload_model wall_s=%.2f read_s=%.2f read_gb=%.2f "
                     "read_gbps=%.2f wait_s=%.2f alloc_s=%.2f index_s=%.2f drain_s=%.2f\n", since(load_begin), read_s,
                     static_cast<double>(read_bytes) / 1e9, read_s > 0 ? static_cast<double>(read_bytes) / 1e9 / read_s : 0.0,
                     wait_s, alloc_s, index_s, since(drain_begin));
    if (scratch) cudaFree(scratch);
    cudaFreeHost(staging[0]);
    cudaFreeHost(staging[1]);
    cudaEventDestroy(done[0]);
    cudaEventDestroy(done[1]);
    // HC: pack every mixer's down/up once; the raw Q8_0 copies are dropped.
    hc_attn.resize(geometry.model.layers);
    hc_ffn.resize(geometry.model.layers);
    std::vector<std::string> packed_raw;
    auto pack = [&](const std::string& prefix) {
        void* base = dev_alloc<std::uint8_t>(hc::hc_packed_bytes(), "hc packed");
        hc_storage.push_back(base);
        const auto packed = hc::hc_packed_view(base);
        hc::hc_pack(w.get(prefix + "_down.weight"), w.get(prefix + "_up.weight"), packed, stream);
        packed_raw.push_back(prefix + "_down.weight");
        packed_raw.push_back(prefix + "_up.weight");
        return packed;
    };
    for (std::uint32_t l = 0; l < geometry.model.layers; ++l) {
        hc_attn[l] = pack("blk." + std::to_string(l) + ".hc_attn");
        hc_ffn[l] = pack("blk." + std::to_string(l) + ".hc_ffn");
    }
    if (cfg.decode) hc_out = pack("output_hc");
    // Only the packed copies are read after this (every hc kernel takes HcPacked): free the raw Q8_0 mixes once the packs
    // are done (~0.68 GB of VRAM, one more 32K serve session). weights_gb keeps reporting the uploaded bytes.
    ck(cudaStreamSynchronize(stream), "hc pack");
    for (const auto& name : packed_raw) {
        const auto it = w.tensors.find(name);
        if (it == w.tensors.end()) continue;
        ck(cudaFree(it->second), "free raw hc mix");
        w.tensors.erase(it);
    }
    lw.resize(geometry.model.layers);
    if (tier) tier->alloc_slots();
    for (std::uint32_t l = 0; l < geometry.model.layers; ++l) {
        const std::string blk = "blk." + std::to_string(l);
        for (std::uint32_t i = 0; i < kLayerTensors; ++i) {
            const auto it = w.tensors.find(blk + kLayerTensorSuffix[i]);
            if (it != w.tensors.end()) lw[l].p[i] = it->second;  // GDN-only / QSA-only tensors are absent elsewhere
        }
        const auto output_plan = qsa_output_weight_plans.find(blk + kLayerTensorSuffix[k_attn_output_weight]);
        if (output_plan != qsa_output_weight_plans.end()) lw[l].qsa_output = bind_qsa_output_launch(output_plan->second);
        for (const auto& t : info.tensors) {
            if (t.name == blk + ".ffn_gate_exps.weight") lw[l].gate_type = t.ggml_type;
            if (t.name == blk + ".ffn_down_exps.weight") lw[l].down_type = t.ggml_type;
        }
        if (tier) {  // the routed kernels read the slot buffers (slot S = the zero expert)
            lw[l].p[k_ffn_gate_exps_weight] = const_cast<void*>(tier->slot_gate(l));
            lw[l].p[k_ffn_up_exps_weight] = const_cast<void*>(tier->slot_up(l));
            lw[l].p[k_ffn_down_exps_weight] = const_cast<void*>(tier->slot_down(l));
        }
        moe::Weights probe;
        probe.arithmetic=cfg.expert_arithmetic;
        probe.gate_type = lw[l].gate_type;
        probe.down_type = lw[l].down_type;
        native_experts = native_experts || moe::native_types(probe);
    }
    if (cfg.forms.hc_mma) {  // FAST hc_mma: its FP16 range argument is checked on this model's weights (qwen_hc_fp16_range.hpp)
        namespace hr = strix::cuda::qwen_hc::fp16_range;
        hr::Scan scan;
        std::vector<float> host(4U * geometry.model.expanded());
        for (std::uint32_t l = 0; l < geometry.model.layers; ++l)
            for (const auto& [norm, inject] : {std::pair{k_hc_attn_norm, k_hc_attn_inject}, std::pair{k_hc_ffn_norm, k_hc_ffn_inject}}) {
                if (!lw[l].p[norm] || !lw[l].p[inject]) throw std::runtime_error("hc_mma admission: HC norm/inject missing in layer " + std::to_string(l));
                ck(cudaMemcpy(host.data(), lw[l].p[norm], geometry.model.expanded() * sizeof(float), cudaMemcpyDeviceToHost), "hc_mma admission norm");
                hr::scan_norm(scan, host.data(), geometry.model.expanded());
                ck(cudaMemcpy(host.data(), lw[l].p[inject], 4U * geometry.model.expanded() * sizeof(float), cudaMemcpyDeviceToHost), "hc_mma admission inject");
                hr::scan_inject(scan, host.data(), 4U * geometry.model.expanded());
            }
        if (const auto why = hr::refusal(scan); !why.empty())
            throw std::runtime_error("hc_mma (qwen-cuda-hc-f16mma-v2) refused for this model: " + why);
        hc_inject_exp = hr::inject_exp(scan);  // every non-zero inject weight survives FP16 (no silent drop)
        std::fprintf(stderr, "hc_mma admission: inject |w| %.4g .. %.4g, operand shift 2^%d (%zu weights would round to FP16 zero "
                     "and %zu to subnormals unshifted)\n", static_cast<double>(scan.inject_min_nonzero_abs),
                     static_cast<double>(scan.inject_max_abs), hc_inject_exp, scan.inject_underflow, scan.inject_subnormal);
    }
    if(cfg.expert_arithmetic!=qwen_packs::ExpertArithmetic::incumbent && route_policy.enabled)
        qwen_route::require_composition(true,qwen_route::Composition::other_weight_pack);
    // Validate the route against source admission. FAST dense transcodes may still have A8 experts.
    if (admission.pack->arithmetic == "exact" && native_experts)
        throw std::logic_error(std::string("Qwen weight pack ") + std::string(admission.pack->id) + " disagrees with the expert route");
    ck(cudaStreamSynchronize(stream), "hc pack");
    if (cfg.prefill_allocation) {
        cudaDeviceProp props{};
        ck(cudaGetDeviceProperties(&props, cfg.device), "prefill low-bit device");
        const auto dev = lowprec::device_for_sm(static_cast<unsigned>(props.major), static_cast<unsigned>(props.minor));
        const auto caps = lowprec::capabilities(dev);
        prefill_lowbit_int8 = caps.supports(lowprec::MatrixClass::int8);
        for (std::uint32_t l = 0; l < geometry.model.layers; ++l)
            allocated_prefill[l] = ::strix::qwen::prefill_lowbit::bind(*cfg.prefill_allocation, l,
                                                                    weight::PrefillAllocation::Width::four);
        if (cfg.turbo_onfly_nvfp4 || caps.supports(lowprec::MatrixClass::nvfp4)) convert_onfly();
    } else if (cfg.turbo_onfly_nvfp4) {
        convert_onfly();
    }
#ifdef STRIX_QWEN_CUDA_DENSE_CORE
    if (pack_dense) pack_dense_tiles();
#endif
}
#endif

#ifdef STRIX_QWEN_CUDA_DENSE_CORE
struct DenseTileBudget {
    std::size_t bytes = 0, scratch_bytes = 0, stage = 0;
    static constexpr std::size_t converter_bytes = 2 * sizeof(float);

    bool add(const gguf::TensorInfo& t) {
        if (t.dimensions.size() != 2 || (t.ggml_type != 8 && t.ggml_type != 30)) return false;
        const auto k = t.dimensions[0], n = t.dimensions[1];
        if (!k || !n || k > UINT32_MAX || n > UINT32_MAX ||
            !cc::nvfp4_shape_ok(static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(k))) return false;
        const std::size_t count = std::size_t{n} * k;
        const bool q8 = t.ggml_type == 8;
        if (count > UINT32_MAX || t.byte_size != (q8 ? count / 32 * 34 : count * 2))
            throw std::runtime_error("Invalid NVFP4 dense source: " + t.name);
        const auto size = cc::nvfp4_bytes(static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(k));
        if (size > SIZE_MAX - bytes) throw std::overflow_error("NVFP4 dense arena overflow");
        bytes += size;
        scratch_bytes = std::max(scratch_bytes, count * 2);
        stage = std::max(stage, std::size_t{k + n} * dn::DecodeTiles::chunk);
        return true;
    }
};

// Plan after incumbent allocations. Read BF16 directly from its part because the resident
// copy has already been transcoded to Q8_0 for the incumbent path.
void Prefill::Impl::pack_dense_tiles() {
    struct Source {
        std::string part;
        gguf::TensorInfo tensor;
        const void* q8;
    };
    std::unordered_map<std::string, const void*> roles;
    for (std::uint32_t l = 0; l < geometry.model.layers; ++l)
        for (const auto role : kDenseRoles)
            if (lw[l].p[role]) roles.emplace("blk." + std::to_string(l) + kLayerTensorSuffix[role], lw[l].p[role]);

    std::vector<Source> sources;
    DenseTileBudget budget;
    const auto parts = model_parts(cfg.model_gguf);
    for (const auto& part : parts) {
        const auto header = read_gguf_split(part, parts.front());
        for (const auto& t : header.tensors) {
            const auto it = roles.find(t.name);
            if (it == roles.end() || !budget.add(t)) continue;
            sources.push_back({part, t, t.ggml_type == 8 ? it->second : nullptr});
        }
    }
    const auto [bytes, scratch_bytes, stage] = budget;
    if (!bytes) throw std::runtime_error("Qwen NVFP4 dense: no eligible Q8_0 or BF16 projections");
    std::size_t available = 0, total = 0;
    ck(cudaMemGetInfo(&available, &total), "NVFP4 dense memory");
    // Include the shared converter's two device scalars even when sysmem spill is allowed.
    for (const std::size_t need : {vram_headroom_bytes(), bytes, scratch_bytes, DenseTileBudget::converter_bytes}) {
        if (need > available) throw std::runtime_error("Qwen NVFP4 dense: insufficient VRAM headroom");
        available -= need;
    }
    tiered::require_budget(bytes + scratch_bytes + DenseTileBudget::converter_bytes, "NVFP4 dense");
    std::unique_ptr<std::uint8_t, FreeOnfly> arena(dev_alloc<std::uint8_t>(bytes, "NVFP4 dense tiles"));
    std::unique_ptr<__nv_bfloat16, FreeOnfly> scratch(dev_alloc<__nv_bfloat16>(scratch_bytes / 2, "NVFP4 dense scratch"));
    std::size_t offset = 0;
    for (const auto& source : sources) {
        const auto& t = source.tensor;
        const auto in = static_cast<std::uint32_t>(t.dimensions[0]);
        const auto out = static_cast<std::uint32_t>(t.dimensions[1]);
        if (source.q8) {
            const auto blocks = t.byte_size / 34;
            dequant_q8_0_to_bf16_kernel<<<static_cast<unsigned>((blocks + 7) / 8), 256, 0, stream>>>(
                static_cast<const std::uint8_t*>(source.q8), scratch.get(), blocks);
            ck(cudaGetLastError(), "NVFP4 dense Q8_0 unpack");
        } else {
            std::ifstream file(source.part, std::ios::binary);
            std::vector<char> raw(t.byte_size);
            if (!file.seekg(t.absolute_offset).read(raw.data(), static_cast<std::streamsize>(raw.size())))
                throw std::runtime_error("Short BF16 read: " + t.name);
            ck(cudaMemcpyAsync(scratch.get(), raw.data(), raw.size(), cudaMemcpyHostToDevice, stream), "NVFP4 BF16");
            ck(cudaStreamSynchronize(stream), "NVFP4 BF16 upload");
        }
        auto* dst = arena.get() + offset;
        cc::DenseWeight tile{dst, cc::WeightFormat::nvfp4, out, in};
        ck(cc::nvfp4_quantize_bf16(scratch.get(), out, in, dst, &tile.gscale, stream), "NVFP4 dense pack");
        tile.nvfp4_splits = 1;  // no lazy workspace allocation during graph capture
        if (!dense_tiles.weights.emplace(roles.at(t.name), tile).second) throw std::runtime_error("Duplicate dense tensor: " + t.name);
        offset += cc::nvfp4_bytes(out, in);
    }
    ck(cudaStreamSynchronize(stream), "NVFP4 dense ready");
    onfly_allocations.emplace_back(std::move(arena));
    scratch.reset();
    std::unique_ptr<float, FreeOnfly> staging(dev_alloc<float>(stage, "NVFP4 decode staging"));
    dense_tiles.scratch = staging.get();
    onfly_allocations.emplace_back(std::move(staging));
    std::fprintf(stderr, "Qwen NVFP4 dense: packed %zu projections (%zu bytes), decode windows only\n",
                 dense_tiles.weights.size(), bytes);
}
#endif

// TURBO onfly (qwen-turbo-v1, onfly-nvfp4-rtn-g16): the Qwen adapter's declaration of which tensors convert. Dense Q8_0
// projections of the target only: GDN in (qkv, z) / out, QSA q/k/v/o, shared expert gate/up/down. Routed experts
// (Q4_K: 4.5 -> 4.5 bpw, nothing to save; Q5_1 down: +20 GB beside the source), the LM head, the hyper-connection mixes,
// the router and the MTP draft head keep their pack form. The Q8_0 source stays: prefill blocks (>= 16 rows) and the
// draft read it; decode windows read the image (qwen_dense OnflyScope in run_block).
void Prefill::Impl::convert_onfly() {
    namespace a8 = strix::cuda::core::nvfp4_a8;
    namespace pk = strix::weight::microscaled::nvfp4_a8_pack;
    // TURBO converted / pack writer (strix/weight/formats/nvfp4_a8_pack.hpp): the same tensors, the same images; the pack is
    // keyed by the source tensor's identity read from its part file now.
    const bool use_pack = !cfg.turbo_pack.empty(), save_pack = !cfg.turbo_save_pack.empty();
    if (use_pack && save_pack) throw std::invalid_argument("--turbo-save-pack writes the images of an onfly load, not of a pack");
    if (save_pack && !cfg.turbo_onfly_nvfp4)
        throw std::invalid_argument("--turbo-save-pack needs --profile turbo --turbo-weights onfly (the images it writes)");
    std::vector<std::string> parts;
    std::map<std::string, std::pair<std::string, gguf::TensorInfo>> part_of;
    std::optional<pk::Index> pack_index;
    std::ifstream pack_in;
    std::vector<pk::HostImage> saved;
    if (use_pack || save_pack) {
        parts = model_parts(cfg.model_gguf);
        for (const auto& p : parts)
            for (const auto& t : read_gguf_split(p, parts.front()).tensors) part_of.emplace(t.name, std::make_pair(p, t));
        if (use_pack) {
            pack_index = pk::read_index(cfg.turbo_pack);
            pack_in.open(cfg.turbo_pack, std::ios::binary);
            if (!pack_in) throw std::runtime_error("cannot open " + cfg.turbo_pack);
        }
    }
    const auto source_of = [&](const std::string& name) {
        const auto it = part_of.find(name);
        if (it == part_of.end()) throw std::runtime_error("turbo pack: " + name + " not found in the model parts");
        std::ifstream in(it->second.first, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open " + it->second.first);
        return pk::source_of(in, it->second.second);
    };
    constexpr std::uint32_t kQ8_0 = 8;
    const auto t0 = Clock::now();
    const std::unique_ptr<float, FreeOnfly> scratch(dev_alloc<float>(1, "turbo onfly scratch"));
    for (std::uint32_t l = 0; l < geometry.model.layers; ++l) {
        const std::string blk = "blk." + std::to_string(l);
        const auto& chosen = allocated_prefill[l];
        for (const LayerTensor role : kDenseRoles) {
            const bool prefill = role == k_attn_qkv_weight || role == k_attn_gate_weight ? chosen.gdn_in :
                role == k_ssm_out_weight ? chosen.gdn_out :
                role == k_attn_output_weight ? chosen.attention_out :
                role == k_attn_q_weight || role == k_attn_k_weight || role == k_attn_v_weight ? chosen.attention_in :
                chosen.shared_expert;
            if (!prefill && !cfg.turbo_onfly_nvfp4) continue;
            void* q8 = lw[l].p[role];
            if (!q8) continue;   // GDN-only / QSA-only roles
            const std::string name = blk + kLayerTensorSuffix[role];
            const gguf::TensorInfo* t = nullptr;
            for (const auto& x : info.tensors) if (x.name == name) { t = &x; break; }
            if (!t || t->ggml_type != kQ8_0 || t->dimensions.size() != 2) continue;  // stays in its pack form
            const auto k = static_cast<std::uint32_t>(t->dimensions[0]), n = static_cast<std::uint32_t>(t->dimensions[1]);
            if (k % 64U != 0U) continue;
            a8::Image image;
            auto codes = std::unique_ptr<std::uint8_t, FreeOnfly>(
                dev_alloc<std::uint8_t>(std::uint64_t{n} * (k / 2U), "turbo onfly codes"));
            auto scales = std::unique_ptr<std::uint8_t, FreeOnfly>(
                dev_alloc<std::uint8_t>(std::uint64_t{n} * (k / 16U), "turbo onfly scales"));
            image.codes = codes.get();
            image.scales = scales.get();
            if (use_pack) {
                const pk::Entry& e = pk::require(*pack_index, source_of(name));
                std::vector<std::uint8_t> hc(std::size_t{n} * (k / 2U)), hs(std::size_t{n} * (k / 16U));
                pk::read_image(pack_in, e, hc.data(), hs.data());
                ck(cudaMemcpyAsync(image.codes, hc.data(), hc.size(), cudaMemcpyHostToDevice, stream), "turbo pack codes");
                ck(cudaMemcpyAsync(image.scales, hs.data(), hs.size(), cudaMemcpyHostToDevice, stream), "turbo pack scales");
                ck(cudaStreamSynchronize(stream), "turbo pack upload");
                image.n = n;
                image.k = k;
                image.tensor_scale = e.tensor_scale;
            } else {
                ck(a8::convert_q8_0(q8, n, k, image, scratch.get(), stream), "turbo onfly convert");
                if (save_pack) {
                    pk::HostImage h;
                    h.source = source_of(name);
                    h.tensor_scale = image.tensor_scale;
                    h.codes.resize(std::size_t{n} * (k / 2U));
                    h.scales.resize(std::size_t{n} * (k / 16U));
                    ck(cudaMemcpyAsync(h.codes.data(), image.codes, h.codes.size(), cudaMemcpyDeviceToHost, stream), "turbo save codes");
                    ck(cudaMemcpyAsync(h.scales.data(), image.scales, h.scales.size(), cudaMemcpyDeviceToHost, stream), "turbo save scales");
                    ck(cudaStreamSynchronize(stream), "turbo save download");
                    saved.push_back(std::move(h));
                }
            }
            onfly_allocations.emplace_back(std::move(codes));
            onfly_allocations.emplace_back(std::move(scales));
            dn::OnflyImage reg;
            reg.codes = image.codes;
            reg.scales = image.scales;
            reg.tensor_scale = image.tensor_scale;
            reg.outputs = n;
            reg.width = k;
            if (cfg.turbo_onfly_nvfp4) decode_onfly_images.emplace(q8, reg);
            if (prefill) prefill_lowbit_images.emplace(q8, reg);
            ++onfly_tensors;
            onfly_source_bytes += t->byte_size;
            onfly_image_bytes += a8::image_bytes(n, k);
        }
    }
    ck(cudaStreamSynchronize(stream), "turbo onfly");
    if (save_pack) {
        const auto bytes = pk::write(cfg.turbo_save_pack, parts.front(), gguf::read_file(parts.front()), saved);
        std::fprintf(stderr, "turbo pack written: %s (%zu nvfp4-a8 images, %llu bytes, arithmetic %s)\n",
                     cfg.turbo_save_pack.c_str(), saved.size(), static_cast<unsigned long long>(bytes), a8::kArithmeticId);
    }
    onfly_seconds = std::chrono::duration<double>(Clock::now() - t0).count();
    if (cfg.turbo_onfly_nvfp4 && onfly_tensors == 0) throw std::runtime_error("--turbo-weights onfly: no Q8_0 dense tensor to convert in this pack");
}

void Prefill::Impl::upload_ple() {
    const gguf::TensorInfo* t = nullptr;
    for (const auto& x : info.tensors) if (x.name == "per_layer_token_embd.weight") t = &x;
    if (!t) throw std::runtime_error("per_layer_token_embd.weight not in the model");
    const auto row_bytes = ple_stored_row_bytes(t->ggml_type, pm::kPleHeadDim);
    if (!row_bytes || t->dimensions.size() != 2U || t->dimensions[0] != pm::kPleHeadDim ||
        t->byte_size % row_bytes != 0U || t->dimensions[1] != t->byte_size / row_bytes ||
        t->dimensions[1] < pm::kPleTableRows)
        throw std::runtime_error("PLE table must contain complete BF16, IQ4_NL, Q5_1 or Q8_0 head rows");
    ple_table_type = t->ggml_type;
    ple_table_rows = t->dimensions[1];
    std::FILE* f = std::fopen(ple_part.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + ple_part);
    _fseeki64(f, static_cast<long long>(t->absolute_offset), SEEK_SET);
    constexpr std::uint64_t kChunk = std::uint64_t{1} << 30;
    const bool want_vram = strix::envcfg::flag("STRIX_QRTX_PLE_VRAM", !cfg.turbo_namespace.empty());
    if (want_vram) {
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > t->byte_size + (std::uint64_t{1} << 31)) {
            if (cudaMalloc(&ple_table_vram, t->byte_size) == cudaSuccess) {
                std::uint8_t* stage = nullptr;
                ck(cudaHostAlloc(&stage, std::min(kChunk, t->byte_size), cudaHostAllocDefault), "PLE VRAM staging");
                for (std::uint64_t off = 0; off < t->byte_size; off += kChunk) {
                    const auto n = std::min(kChunk, t->byte_size - off);
                    if (std::fread(stage, 1, static_cast<std::size_t>(n), f) != n) {
                        cudaFreeHost(stage); std::fclose(f); throw std::runtime_error("short read PLE table");
                    }
                    ck(cudaMemcpy(ple_table_vram + off, stage, static_cast<std::size_t>(n), cudaMemcpyHostToDevice), "PLE VRAM upload");
                }
                cudaFreeHost(stage);
                std::fclose(f);
                ple_table_dev = ple_table_vram;
                ple_contract = pm::ple_history_hash_contract();
                std::fprintf(stderr, "PLE table resident in VRAM: %.2f GiB\n", static_cast<double>(t->byte_size) / (1024.0 * 1024.0 * 1024.0));
                return;
            }
        }
        std::fprintf(stderr, "PLE table: STRIX_QRTX_PLE_VRAM requested but falling back to pinned host memory\n");
    }
    ck(cudaHostAlloc(&ple_table_host, t->byte_size, cudaHostAllocMapped | cudaHostAllocPortable), "pinned PLE table");
    for (std::uint64_t off = 0; off < t->byte_size; off += kChunk) {
        const auto n = std::min(kChunk, t->byte_size - off);
        if (std::fread(ple_table_host + off, 1, static_cast<std::size_t>(n), f) != n) throw std::runtime_error("short read PLE table");
    }
    std::fclose(f);
    void* d = nullptr;
    ck(cudaHostGetDevicePointer(&d, ple_table_host, 0), "PLE device view");
    ple_table_dev = static_cast<const std::uint8_t*>(d);
    ple_contract = pm::ple_history_hash_contract();
}

void Prefill::Impl::upload_mtp() {
    if (cfg.mtp_sidecar_gguf.empty()) return;
    const auto sinfo = read_gguf_split(cfg.mtp_sidecar_gguf, cfg.mtp_sidecar_gguf);
    std::FILE* f = std::fopen(cfg.mtp_sidecar_gguf.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + cfg.mtp_sidecar_gguf);
    const std::string wanted[] = {geometry.mtp_name("nextn.enorm.weight"), geometry.mtp_name("nextn.hnorm.weight"),
                                  geometry.mtp_name("nextn.eh_proj.weight"), geometry.mtp_name("hc_attn_norm.weight"),
                                  geometry.mtp_name("hc_attn_down.weight"), geometry.mtp_name("hc_attn_up.weight"),
                                  geometry.mtp_name("indexer.k_proj.weight"), geometry.mtp_name("attn_k.weight"),
                                  geometry.mtp_name("attn_v.weight"), geometry.mtp_name("attn_k_norm.weight")};
    std::vector<std::string> names(std::begin(wanted), std::end(wanted));
    if (cfg.decode) {  // the whole MTP layer for the draft chain
        names.clear();
        for (const auto& x : sinfo.tensors) names.push_back(x.name);
    }
    for (const auto& name : names) {
        const gguf::TensorInfo* t = nullptr;
        for (const auto& x : sinfo.tensors) if (x.name == name) t = &x;
        if (!t) throw std::runtime_error("MTP sidecar lacks " + name);
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(t->byte_size));
        _fseeki64(f, static_cast<long long>(t->absolute_offset), SEEK_SET);
        if (std::fread(bytes.data(), 1, bytes.size(), f) != bytes.size()) throw std::runtime_error("short read " + name);
        void* d = dev_alloc<std::uint8_t>(bytes.size(), name.c_str());
        ck(cudaMemcpy(d, bytes.data(), bytes.size(), cudaMemcpyHostToDevice), "mtp upload");
        mw.tensors[name] = d;
        mw.bytes += bytes.size();
    }
    std::fclose(f);
    const std::uint64_t eh_blocks = std::uint64_t{geometry.model.hidden} * 2 * geometry.model.hidden / 32;  // [2560][5120]
    mtp_eh_q4 = dev_alloc<std::uint8_t>(eh_blocks * 18, "mtp eh q4");
    pm::launch_mtp_q8_to_q4(mw.get(geometry.mtp_name("nextn.eh_proj.weight")), eh_blocks, mtp_eh_q4, stream);
    ck(cudaStreamSynchronize(stream), "mtp q4");
    mtp = true;
}

void Prefill::Impl::upload_draft() {
    if (!cfg.decode || !mtp) return;
    const auto pack = [&](const std::string& down, const std::string& up) {
        void* base = dev_alloc<std::uint8_t>(hc::hc_packed_bytes(), "mtp hc packed");
        hc_storage.push_back(base);
        const auto packed = hc::hc_packed_view(base);
        hc::hc_pack(mw.get(down), mw.get(up), packed, stream);
        return packed;
    };
    mtp_hc_attn = pack(geometry.mtp_name("hc_attn_down.weight"), geometry.mtp_name("hc_attn_up.weight"));
    mtp_hc_ffn = pack(geometry.mtp_name("hc_ffn_down.weight"), geometry.mtp_name("hc_ffn_up.weight"));
    mtp_hc_head = pack(geometry.mtp_name("nextn.hc_head_down.weight"), geometry.mtp_name("nextn.hc_head_up.weight"));
    mtp_attn_inject = dev_alloc<float>(hc::kStreams * geometry.model.expanded(), "mtp attn inject");
    mtp_ffn_inject = dev_alloc<float>(hc::kStreams * geometry.model.expanded(), "mtp ffn inject");
    md::q8_to_f32(mw.get(geometry.mtp_name("hc_attn_inject.weight")), hc::kStreams * geometry.model.expanded(), mtp_attn_inject, stream);
    md::q8_to_f32(mw.get(geometry.mtp_name("hc_ffn_inject.weight")), hc::kStreams * geometry.model.expanded(), mtp_ffn_inject, stream);
    // draft vocabulary: the listed ids (little-endian uint32), else the whole vocabulary
    std::vector<std::uint32_t> ids;
    if (!cfg.draft_vocab.empty()) {
        std::FILE* f = std::fopen(cfg.draft_vocab.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open draft vocabulary " + cfg.draft_vocab);
        std::uint32_t v;
        while (std::fread(&v, 4, 1, f) == 1) if (v < hc::kVocab) ids.push_back(v);
        std::fclose(f);
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    }
    if (ids.empty()) for (std::uint32_t v = 0; v < hc::kVocab; ++v) ids.push_back(v);
    draft_vocab = static_cast<std::uint32_t>(ids.size());
    draft_ids = dev_alloc<std::uint32_t>(ids.size(), "draft ids");
    ck(cudaMemcpy(draft_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "draft ids");
    const std::uint64_t kRowBytes = std::uint64_t{geometry.model.hidden} / 32 * 34;
    draft_head = dev_alloc<std::uint8_t>(ids.size() * kRowBytes, "draft head");
    md::gather_rows(w.get("output.weight"), kRowBytes, draft_ids, draft_vocab, draft_head, stream);
    draft_logits = dev_alloc<float>(ids.size(), "draft logits");
    draft_scratch = dev_alloc<float>(geometry.model.top_k * geometry.model.ffn, "draft moe scratch");
    draft_wide = dev_alloc<std::uint16_t>(3 * geometry.model.expanded(), "draft wide");
    draft_token = dev_alloc<std::uint32_t>(1, "draft token");
    draft_sel = dev_alloc<std::uint32_t>(2 * kMaxStepRows, "draft selections");
    ck(cudaMallocHost(&draft_sel_pinned, 2ULL * kMaxStepRows * sizeof(std::uint32_t)), "pinned draft selections");
    draft_pos = dev_zero<std::uint64_t>(kMaxStepRows, "draft positions");
    ck(cudaMallocHost(&draft_pos_pinned, (kMaxStepRows + 1U) * sizeof(std::uint64_t)), "pinned draft positions");
    std::memset(draft_pos_pinned, 0, (kMaxStepRows + 1U) * sizeof(std::uint64_t));
    bd_wide = dev_alloc<std::uint16_t>(3ULL * kMaxStepRows * geometry.model.expanded(), "batched draft wide");
    bd_fused = dev_alloc<std::uint16_t>(std::uint64_t{kMaxStepRows} * geometry.model.expanded(), "batched draft fused");
    bd_logits = dev_alloc<float>(std::uint64_t{kMaxStepRows} * ids.size(), "batched draft logits");
    bd_token = dev_alloc<std::uint32_t>(kMaxStepRows, "batched draft tokens");
    ck(cudaMallocHost(&bd_token_pinned, std::uint64_t{kMaxStepRows} * sizeof(std::uint32_t)), "pinned batched draft tokens");
    bd_sel = dev_alloc<std::uint32_t>(2ULL * kMaxStepRows * kMaxStepRows, "batched draft selections");
    ck(cudaMallocHost(&bd_sel_pinned, 2ULL * kMaxStepRows * kMaxStepRows * sizeof(std::uint32_t)), "pinned batched draft selections");
    teacher_hidden = dev_alloc<std::uint16_t>((cohort_plan::kMaxWindowRows + 1) * geometry.model.expanded(), "teacher hidden");
    teacher_next = dev_alloc<std::uint32_t>(cohort_plan::kMaxWindowRows + 1, "teacher next");
    const std::uint32_t teacher_pin_words = std::max(window_stride, cohort_plan::kMaxWindowRows + 1U);
    ck(cudaMallocHost(&teacher_next_pinned, std::uint64_t{teacher_pin_words} * sizeof(std::uint32_t)), "pinned teacher next");
    ck(cudaStreamSynchronize(stream), "draft upload");
    if (qrtx_screened_head_enabled() && draft_head && draft_vocab > 0U) {
        namespace hs = strix::cuda::core::head_screened;
        const unsigned width = geometry.model.hidden;
        const unsigned max_lanes = std::min<unsigned>(kMaxStepRows, strix::core::screened_head_plan::kMaxLanes);
        const unsigned bits = qrtx_screened_head_bits();
        auto screen = std::make_unique<hs::ResidentQ8Screen>(
            static_cast<const std::uint8_t*>(draft_head), static_cast<std::size_t>(kRowBytes),
            draft_vocab, width, 0.0F, stream, bits, max_lanes);
        if (screen && screen->usable()) {
            draft_screen_x = dev_alloc<float>(std::uint64_t{max_lanes} * width, "draft screen x");
            std::fprintf(stderr, "qwen cuda screened draft head: %u-bit plane, vocab %u, width %u, max_lanes %u (%.1f MiB)\n",
                         screen->plane_bits(), draft_vocab, width, max_lanes,
                         static_cast<double>(screen->device_bytes()) / (1024.0 * 1024.0));
            draft_screen = std::move(screen);
        }
    }
}

// The BlockFields buffers for blocks of up to `rows` rows (the current BlockFields set). qsa_chunk: rows per QSA chunk
// of the attention workspace (the same for every set, so the chunking never differs between sets).
void Prefill::Impl::allocate_block(std::uint32_t rows, std::uint32_t qsa_chunk, bool engine_set) {
    const tiered::AllocationBudget budget(plan.card.free, plan.decision.budget);
    cap = rows;
    const std::uint64_t R = cap;
    ids = dev_zero<std::uint32_t>(R, "ids");
    emb = dev_zero<std::uint16_t>(R * geometry.model.hidden, "emb");
    wide_a = dev_zero<std::uint16_t>(R * geometry.model.expanded(), "wide a");
    wide_b = dev_zero<std::uint16_t>(R * geometry.model.expanded(), "wide b");
    if (engine_set && cfg.decode_f32_residual) {
        const auto decode_rows = std::min(cap, window_stride);
        wide_a_f32 = dev_zero<float>(std::uint64_t{decode_rows} * geometry.model.expanded(), "FP32 wide a");
        wide_b_f32 = dev_zero<float>(std::uint64_t{decode_rows} * geometry.model.expanded(), "FP32 wide b");
        router_f32 = dev_zero<float>(std::uint64_t{decode_rows} * geometry.model.hidden, "FP32 router input");
    }
    tap = dev_zero<std::uint16_t>(qmd::tap_rows(window_stride, cap) * geometry.model.expanded(), "tap");  // window rows, then the block's (block_tap)
    hidden = dev_zero<std::uint16_t>(R * geometry.model.hidden, "hidden");
    step_out = dev_zero<std::uint16_t>(R * geometry.model.hidden, "step out");
    injection = dev_zero<float>(R * 4, "injection");
    normalized = dev_zero<float>(R * hc::kNormalizedPitch, "hc normalized");
    codes = dev_zero<std::int8_t>(R * geometry.a8_width(), "a8 codes");
    deltas = dev_zero<float>(R * (geometry.a8_width() / 32), "a8 deltas");
    gdn_rows = dev_zero<float>(R * gdn_stride, "gdn rows");
    tiered::require_budget(std::max(gdn::core_scratch_bytes(cap), gdn::multi_scratch_bytes()), "gdn scratch");
    strix::cuda::require_vram(std::max(gdn::core_scratch_bytes(cap), gdn::multi_scratch_bytes()), "gdn scratch");
    ck(cudaMalloc(&gdn_scratch, std::max(gdn::core_scratch_bytes(cap), gdn::multi_scratch_bytes())), "gdn scratch");
    q_gate = dev_zero<float>(R * qsa::kQGateWidth, "q gate");
    qk = dev_zero<float>(R * qsa::kKvWidth, "k");
    qv = dev_zero<float>(R * qsa::kKvWidth, "v");
    index_q = dev_zero<float>(R * qsa::kIndexQWidth, "index q");
    index_k = dev_zero<float>(R * qsa::kIndexDim, "index k");
    attn_out = dev_zero<float>(R * qsa::kAttnWidth, "attention out");
    tiered::require_budget(qsa::workspace_bytes(qsa_chunk, cfg.max_positions), "qsa workspace");
    qws = qsa::allocate_workspace(qsa_chunk, cfg.max_positions);
    logits = dev_zero<float>(R * geometry.model.experts, "router logits");
    routes = dev_zero<std::uint32_t>(R * geometry.model.top_k, "routes");
    route_w = dev_zero<float>(R * geometry.model.top_k, "route weights");
    shared_out = dev_zero<std::uint16_t>(R * geometry.model.hidden, "shared out");
    routed_out = dev_zero<std::uint16_t>(R * geometry.model.hidden, "routed out");
    combined = dev_zero<std::uint16_t>(R * geometry.model.hidden, "combined");
    shared_ws = dev_zero<float>(R * 2U * geometry.model.shared_ffn, "shared workspace");
    moe_codes = dev_zero<std::int8_t>(R * geometry.model.hidden, "moe codes");
    moe_deltas = dev_zero<float>(R * (geometry.model.hidden / 32), "moe deltas");
    moe_sums = dev_zero<std::int32_t>(R * (geometry.model.hidden / 32), "moe sums");
    moe_status = dev_zero<std::uint32_t>(R * 4, "moe status");
    moe_acc = dev_zero<float>(R * geometry.model.hidden, "moe accumulation");
    moe_dcodes = dev_zero<std::int8_t>(R * geometry.model.top_k * geometry.model.ffn, "moe down codes");
    moe_ddeltas = dev_zero<float>(R * geometry.model.top_k * geometry.model.ffn / 32, "moe down deltas");
    moe_dsums = dev_zero<std::int32_t>(R * geometry.model.top_k * geometry.model.ffn / 32, "moe down sums");
    if (route_policy.enabled) {
        const auto storage = qwen_route::layout(cap, true);
        moe_raw = reinterpret_cast<float*>(dev_zero<std::uint16_t>(storage.bytes / 2U, "moe BF16 raw dots"));
    } else {
    moe_raw = dev_zero<float>(R * geometry.model.top_k * geometry.model.hidden, "moe raw dots");
    }
    if (native_experts) moe_inter = dev_zero<float>(R * geometry.model.top_k * 2 * geometry.model.ffn, "moe native h");
    const auto sz = moe::csr_sizes(cap);
    csr.summary = dev_zero<std::uint32_t>(32, "csr");
    csr.offsets = dev_zero<std::uint32_t>(geometry.model.experts + 1, "csr");
    csr.touched = dev_zero<std::uint32_t>(geometry.model.experts, "csr");
    csr.rows = dev_zero<std::uint32_t>(sz.assignments, "csr");
    csr.slots = dev_zero<std::uint32_t>(sz.assignments, "csr");
    csr.batch_experts = dev_zero<std::uint32_t>(sz.max_batches, "csr");
    csr.batch_begins = dev_zero<std::uint32_t>(sz.max_batches + 1, "csr");
    csr.tile_count = dev_zero<std::uint32_t>(1, "csr");
    csr.tile_experts = dev_zero<std::uint32_t>(sz.max_tiles, "csr");
    csr.tile_begins = dev_zero<std::uint32_t>(sz.max_tiles + 1, "csr");
    ck(cudaMallocHost(&ple_ids_host, R * pm::kPleHeads * 8), "pinned ple ids");
    ck(cudaMallocHost(&tok_pinned, R * 4), "pinned block tokens");
    ple_ids = dev_zero<std::uint64_t>(R * pm::kPleHeads, "ple ids");
    ple_rows = dev_zero<std::uint16_t>(R * pm::kPleWidth, "ple rows");
    ple_keys = dev_zero<float>(R * pm::kExpanded, "ple keys");
    ple_values = dev_zero<float>(R * pm::kHidden, "ple values");
    ple_gates = dev_zero<float>(R * 4, "ple gates");
    ple_status = dev_zero<std::uint32_t>(1, "ple status");
    if (mtp) {
        tiered::require_budget(pm::mtp_workspace_bytes(cap), "mtp workspace");
        strix::cuda::require_vram(pm::mtp_workspace_bytes(cap), "mtp workspace");
        ck(cudaMalloc(&mtp_ws, pm::mtp_workspace_bytes(cap)), "mtp workspace");
        mtp_next = dev_zero<std::uint32_t>(R, "mtp next");
        mtp_status = dev_zero<std::uint32_t>(1, "mtp status");
        ck(cudaMallocHost(&next_pinned, R * 4), "pinned mtp next");
        if (engine_set) next_host.resize(R);  // run()'s pageable MTP staging (the engine set only)
    }
}

// Block fit (Config::block_fit, strix/rows_fit.hpp): the engine block set is the one consumer whose size is a free
// choice, so it is allocated after weights, decode buffers, draft and session 0, with the largest capacity (1024-row
// steps from the schedule maximum) that still leaves block_fit_reserve_mib free; the schedule is clamped to it.
// Bitwise: block rows only change how many rows a launch covers.
void Prefill::Impl::allocate_fitted_block() {
    const auto want = round_up(*std::max_element(cfg.block_schedule.begin(), cfg.block_schedule.end()), 16U);
    const std::uint64_t reserve = std::uint64_t{cfg.block_fit_reserve_mib} << 20U;
    const auto drop = [&] {  // the engine stream lives in BlockFields but is not the block's: keep it
        cudaStream_t keep = stream;
        stream = nullptr;
        free_block(static_cast<BlockFields&>(*this));
        stream = keep;
    };
    // Tier routes are fixed-size per row and outside BlockFields (drop keeps them): allocate them for the
    // largest capacity first, so the reserve check below sees them; the kernels read the [cap][kTopK] prefix.
    if (tier) tier_routes = dev_zero<std::uint32_t>(std::uint64_t{want} * geometry.model.top_k, "tier slot routes");
    std::uint64_t fit_free_mib = 0, fit_total_mib = 0;
    const auto fit = strix::rows_fit::fit(want, std::min<std::uint32_t>(want, 1024U), 1024U, [&](std::uint32_t rows) {
        try {
            allocate_block(rows, std::min<std::uint32_t>(rows, 1024U), true);
        } catch (const std::runtime_error& e) {
            const std::string_view what(e.what());
            if (what.find("VRAM full") == std::string_view::npos && what.find("out of memory") == std::string_view::npos) throw;
            drop();
            return false;
        }
        std::size_t free_bytes = 0, total_bytes = 0;
        ck(cudaMemGetInfo(&free_bytes, &total_bytes), "block fit");
        if (free_bytes >= reserve) {
            fit_free_mib = free_bytes >> 20U;  // counter: CUDA-visible free VRAM left by the chosen capacity
            fit_total_mib = total_bytes >> 20U;
            return true;
        }
        drop();
        return false;
    });
    if (fit.reduced()) {
        cfg.block_schedule = strix::rows_fit::clamp_schedule(cfg.block_schedule, cap);
        cfg.final_block_rows = std::min(cfg.final_block_rows, cap);
        block_fit_note = std::to_string(fit.want) + "->" + std::to_string(cap) + " rows (reserve " +
                         std::to_string(cfg.block_fit_reserve_mib) + " MiB; CUDA free " + std::to_string(fit_free_mib) +
                         " of " + std::to_string(fit_total_mib) + " MiB)";
    }
}

void Prefill::Impl::allocate() {
    gdn_stride = geometry.gdn_stride();
    const auto rows = round_up(*std::max_element(cfg.block_schedule.begin(), cfg.block_schedule.end()), 16U);
    if (cfg.decode && !tier && !route_policy.enabled)
        window_stride = std::min(rows, cohort_plan::window_workspace_rows());
    if (!cfg.block_fit) {  // fit: block and tier routes after session 0 (allocate_fitted_block)
        allocate_block(rows, std::min<std::uint32_t>(rows, 1024U), true);
        if (tier) tier_routes = dev_zero<std::uint32_t>(std::uint64_t{cap} * geometry.model.top_k, "tier slot routes");
    }
    if (cfg.decode) {
        head_logits = dev_zero<float>(std::uint64_t{window_stride} * hc::kVocab, "head logits");
        // [window_stride] ids, then the shared head pick's chunk workspace (strix/head_argmax.hpp)
        argmax_dev = dev_zero<std::uint32_t>(window_stride + strix::head_argmax::workspace_bytes(window_stride) / 4U, "argmax");
        ck(cudaMallocHost(&ids_pinned, window_stride * 4), "pinned ids");
        ck(cudaMallocHost(&argmax_pinned, window_stride * 4), "pinned argmax");
        moe_sticky = dev_zero<std::uint32_t>(1 + window_stride, "moe sticky");
        seg_table = dev_zero<SegTable>(kMaxStepRows, "graph descriptor table");
        ck(cudaMallocHost(&seg_table_pinned, kMaxStepRows * sizeof(SegTable)), "pinned descriptor table");
        std::memset(seg_table_pinned, 0, kMaxStepRows * sizeof(SegTable));
        tap_pos_dev = dev_zero<std::uint64_t>(1, "tap position");
        ck(cudaMallocHost(&tap_pos_pinned, sizeof(std::uint64_t)), "pinned tap position");
        *tap_pos_pinned = 0;
        if (strix::envcfg::flag("STRIX_QRTX_GDN_REPLAY", false) && strix::envcfg::flag("STRIX_QRTX_GDN_DECODE", true)) {
            gdn_replay = dev_alloc<gdn::ReplayWindow>(1, "GDN replay window");
            ck(cudaMallocHost(&gdn_replay_pinned, sizeof(gdn::ReplayWindow)), "pinned GDN replay window");
        }
        const auto map_count = geometry.model.qsa_layers() + kMaxStepRows;
        qsa_maps = dev_zero<qsa::ReplaySegmentMap>(map_count, "qsa segment maps");
        ck(cudaMallocHost(&qsa_maps_pinned, map_count * sizeof(qsa::ReplaySegmentMap)), "pinned qsa segment maps");
        for (std::uint32_t i = 0; i < map_count; ++i) qsa_maps_pinned[i] = qsa::ReplaySegmentMap{};
        ck(cudaMallocHost(&moe_sticky_pinned, (1 + window_stride) * 4), "pinned moe sticky");
        win_rows = dev_zero<float>(std::uint64_t{geometry.model.gdn_layers()} * window_stride * gdn_stride, "window gdn rows");
        win_raw = dev_zero<float>(std::uint64_t{geometry.model.gdn_layers()} * window_stride * gdn::kConvWidth, "window conv inputs");
        if (qrtx_screened_head_enabled()) {
            namespace hs = strix::cuda::core::head_screened;
            const void* head = w.get("output.weight");
            const unsigned width = geometry.model.hidden;
            const std::size_t q8_rb = std::size_t{width / 32U} * 34U;
            const unsigned max_lanes = std::min<unsigned>(window_stride, strix::core::screened_head_plan::kMaxLanes);
            const unsigned bits = qrtx_screened_head_bits();
            auto screen = std::make_unique<hs::ResidentQ8Screen>(
                static_cast<const std::uint8_t*>(head), q8_rb, hc::kVocab, width, 0.0F, stream, bits, max_lanes);
            if (screen && screen->usable()) {
                target_screen_x = dev_alloc<float>(std::uint64_t{max_lanes} * width, "target screen x");
                std::fprintf(stderr, "qwen cuda screened head: %u-bit plane, vocab %u, width %u, max_lanes %u (%.1f MiB)\n",
                             screen->plane_bits(), hc::kVocab, width, max_lanes,
                             static_cast<double>(screen->device_bytes()) / (1024.0 * 1024.0));
                target_screen = std::move(screen);
            }
        }
    }
    // host staging: every row component's rows plus the fixed blob
    const std::uint64_t P = cfg.max_positions;
    host_bytes = P * (geometry.model.qsa_layers() * geometry.kv_row_bytes() + geometry.model.qsa_layers() * geometry.index_row_bytes() + geometry.kv_row_bytes() + geometry.index_row_bytes()) +
                 state_bytes(geometry.model.gdn_layers()) + geometry.model.gdn_layers() * geometry.gdn_conv_layer_bytes() + geometry.ple_conv_bytes() + 16 + geometry.model.expanded() * 2;
    if (cfg.export_state) ck(cudaMallocHost(&host, host_bytes), "pinned export staging");  // device-only runs need none
}

// Device bytes of a session's position buffers at `positions` (alloc_rows allocates exactly these): per QSA ordinal KV
// P*1024 BF16, raw index P*128 BF16, pooled keys ceil(P/4)*128 F32; with MTP the same three over the predictor cache.
std::uint64_t Prefill::Impl::rows_bytes_at(std::uint64_t P) const {
    const std::uint64_t one = P * geometry.kv_row_bytes() + P * geometry.index_row_bytes() + (P + qsa::kRatio - 1U) / qsa::kRatio * qsa::kIndexDim * 4;
    return geometry.model.qsa_layers() * one + (mtp ? one : 0U);
}

std::uint64_t Prefill::Impl::fixed_session_bytes() const {
    std::uint64_t b = state_bytes(geometry.model.gdn_layers()) + geometry.model.gdn_layers() * geometry.gdn_conv_layer_bytes() + geometry.ple_conv_bytes();
    if (cfg.decode) b += state_bytes(geometry.model.gdn_layers()) + geometry.model.gdn_layers() * geometry.gdn_conv_layer_bytes() + geometry.ple_conv_bytes();
    if (mtp && cfg.decode) b += geometry.model.expanded() * 2;
    return b;
}

// The position buffers of one session at `positions` (every kernel indexes them by position only: the capacity is a
// bound, never a stride). On failure the session keeps no row buffer.
void Prefill::Impl::alloc_rows(SessionState& s, std::uint64_t P) {
    if (P == 0 || P > cfg.max_positions) throw std::invalid_argument("session positions 1..max_positions");
    std::uint64_t added = 0;
    // Tiered residency: a resize is held to the same card budget as the first allocation (no-op when tiering is off).
    const tiered::AllocationBudget budget(plan.card.free, plan.decision.budget);
    const auto alloc = [&](std::uint64_t bytes, const char* what) {
        void* p = nullptr;
        tiered::require_budget(std::max<std::uint64_t>(bytes, 1), what);
        strix::cuda::require_vram(std::max<std::uint64_t>(bytes, 1), what);
        ck(cudaMalloc(&p, std::max<std::uint64_t>(bytes, 1)), what);
        s.row_allocations.push_back(p);
        s.bytes += bytes;
        added += bytes;
        return p;
    };
    s.kv.clear();
    s.raw_index.clear();
    s.pooled.clear();
    try {
        for (std::uint32_t o = 0; o < geometry.model.qsa_layers(); ++o) {
            s.kv.push_back(static_cast<std::uint16_t*>(alloc(P * geometry.kv_row_bytes(), "kv")));
            s.raw_index.push_back(static_cast<std::uint16_t*>(alloc(P * geometry.index_row_bytes(), "raw index")));
            s.pooled.push_back(static_cast<float*>(alloc((P + qsa::kRatio - 1U) / qsa::kRatio * qsa::kIndexDim * 4, "pooled index keys")));
        }
        if (mtp) {
            s.mtp_kv = static_cast<std::uint16_t*>(alloc(P * geometry.kv_row_bytes(), "mtp kv"));
            s.mtp_pooled = static_cast<float*>(alloc((P + qsa::kRatio - 1U) / qsa::kRatio * qsa::kIndexDim * 4, "mtp pooled keys"));
            s.mtp_index = static_cast<std::uint16_t*>(alloc(P * geometry.index_row_bytes(), "mtp index"));
        }
    } catch (...) {
        for (void* p : s.row_allocations) cudaFree(p);
        s.row_allocations.clear();
        s.kv.clear();
        s.raw_index.clear();
        s.pooled.clear();
        s.mtp_kv = s.mtp_index = nullptr;
        s.mtp_pooled = nullptr;
        s.bytes -= added;
        throw;
    }
    s.capacity = P;
}

// The per-session device state (same buffers the single-session engine allocated; position buffers at `positions`).
SessionState& Prefill::Impl::new_session(std::uint64_t P) {
    const tiered::AllocationBudget budget(plan.card.free, plan.decision.budget);
    tiered::require_budget(residency::session_bytes(plan.session, static_cast<std::uint32_t>(P)), "session");
    auto s = std::make_unique<SessionState>();
    s->pooled_valid.resize(geometry.model.qsa_layers());
    s->id = next_session++;
    const auto alloc = [&](std::uint64_t bytes, const char* what) {
        void* p = nullptr;
        tiered::require_budget(std::max<std::uint64_t>(bytes, 1), what);
        strix::cuda::require_vram(std::max<std::uint64_t>(bytes, 1), what);
        ck(cudaMalloc(&p, std::max<std::uint64_t>(bytes, 1)), what);
        s->allocations.push_back(p);
        s->bytes += bytes;
        return p;
    };
    try {
        alloc_rows(*s, P);
        s->gdn_state = static_cast<float*>(alloc(state_bytes(geometry.model.gdn_layers()), "gdn state"));
        s->gdn_base = s->gdn_state;  // graph key parity: which of the two buffers is current
        s->gdn_conv = static_cast<std::uint16_t*>(alloc(geometry.model.gdn_layers() * geometry.gdn_conv_layer_bytes(), "gdn conv"));
        s->ple_conv = static_cast<std::uint16_t*>(alloc(geometry.ple_conv_bytes(), "ple conv"));
        if (cfg.decode) {
            s->gdn_other = static_cast<float*>(alloc(state_bytes(geometry.model.gdn_layers()), "gdn state window"));
            s->conv_before = static_cast<std::uint16_t*>(alloc(geometry.model.gdn_layers() * geometry.gdn_conv_layer_bytes(), "conv before"));
            s->ple_before = static_cast<std::uint16_t*>(alloc(geometry.ple_conv_bytes(), "ple conv before"));
        }
        if (mtp && cfg.decode) s->held = static_cast<std::uint16_t*>(alloc(geometry.model.expanded() * 2, "held row"));
    } catch (...) {
        for (void* p : s->allocations) cudaFree(p);
        for (void* p : s->row_allocations) cudaFree(p);
        throw;
    }
    s->target_identity = qwen_options::numerical_identity(cfg).hash;
    if (cfg.diagnostic_bf16_mtp) s->diagnostic_generation = qwen_route::new_engine_binding();
    auto& ref = *s;
    sessions.emplace(ref.id, std::move(s));
    return ref;
}

// Graphs and warm-up counts that captured this session's pointers (keys: session, layout pairs).
void Prefill::Impl::drop_session_graphs(SessionId session) {
    const auto uses = [&](const GraphKey& k) {
        if (!k.empty() && k[0] >= kTableKey - 1U) return false;  // descriptor-table graphs bake no session pointer
        for (std::size_t i = 0; i < k.size(); i += 2) if (k[i] == session) return true;
        return false;
    };
    for (auto it = graphs.begin(); it != graphs.end();) {
        if (uses(it->first)) { auto next = std::next(it); drop_graph(it); it = next; } else ++it;
    }
    for (auto it = warmed.begin(); it != warmed.end();) it = uses(it->first) ? warmed.erase(it) : std::next(it);
}

void Prefill::Impl::drop_graph(std::map<GraphKey, StepGraph>::iterator it) {
    for (auto exec : it->second.seg) cudaGraphExecDestroy(exec);
    graphs.erase(it);
    ++graph_evictions;
}

// ---- residency: decided from the GGUF headers and the live card/host numbers, before any upload ----
namespace {
constexpr std::uint32_t kTierRows = 256;  // rows per block of the tiered route (the host exchange's capacity)
std::uint64_t scratch_estimate(std::uint32_t block_rows) {
    // ~0.44 MiB of per-row workspace (activations, GDN rows, MoE scratch, raw dots) + fixed pools (GDN, QSA workspace,
    // head logits, context): measured against cudaMemGetInfo after the load (residency_json "engine_bytes").
    return std::uint64_t{block_rows} * (448ULL << 10) + (1280ULL << 20);
}
}  // namespace

static ResidencyPlan plan_residency(const Config& config, const DriverGeometry& geometry) {
    ResidencyPlan r;
    const auto& bound = strix::device::bind_cuda();
    // ONE budget resolver: the bound device profile's cap (strix/device/budget.hpp, the same route_budget the server's
    // admission view uses) is an input of the residency plan; an explicit tighter --vram-budget-gib still wins.
    r.options = config.residency;
    r.options.unified_memory = bound.visible.integrated;
    if (config.diagnostic_bf16_mtp) r.options.protect_draft_residency = false;
    r.options.device_cap = strix::device::route_budget(bound, {}).device_bytes;
    ck(cudaSetDevice(bound.visible.ordinal), "set device");
    auto& m = r.model;
    m.layers = geometry.model.layers;
    m.experts = geometry.model.experts;
    // Routed slot IDs share the expert ID range. Reserve its last ID for the always-miss slot.
    m.max_tiered_slots = m.experts ? m.experts - 1U : 0U;
    m.top_k = geometry.model.top_k;
    m.expert_bytes.assign(geometry.model.layers, 0);
    std::vector<unsigned> expert_kinds(geometry.model.layers, 0);
#ifdef STRIX_QWEN_CUDA_DENSE_CORE
    const bool pack_dense = strix::envcfg::flag("STRIX_QRTX_NVFP4_DENSE", false);
    DenseTileBudget dense;
    std::unordered_set<std::string> dense_roles;
    if (pack_dense) {
        for (std::uint32_t l = 0; l < geometry.model.layers; ++l)
            for (const auto role : kDenseRoles)
                dense_roles.emplace("blk." + std::to_string(l) + kLayerTensorSuffix[role]);
    }
#endif
    for (const auto& part : model_parts(config.model_gguf)) {
        const auto info = read_gguf_split(part, model_parts(config.model_gguf).front());
        qx::validate_model_geometry(info, geometry.model);
        for (const auto& t : info.tensors) {
            if (t.name.rfind("per_layer_token_embd", 0) == 0) { m.host_tables += t.byte_size; continue; }
            if (t.name == "output.weight" && !config.decode) continue;
            if (t.name.find("_exps.") != std::string::npos) {
                if (t.name.rfind("blk.", 0) == 0) {
                    const auto layer = static_cast<std::uint32_t>(std::stoul(t.name.substr(4)));
                    if (layer < geometry.model.layers) {
                        const auto kind = t.name.find("ffn_gate_exps") != std::string::npos ? 0U
                            : t.name.find("ffn_up_exps") != std::string::npos ? 1U
                            : t.name.find("ffn_down_exps") != std::string::npos ? 2U : 3U;
                        if (kind == 3U || (expert_kinds[layer] & (1U << kind)))
                            throw std::invalid_argument("residency: unknown or duplicate expert tensor");
                        validate_qwen_expert(t, kind, geometry.model.hidden, geometry.model.ffn, geometry.model.experts);
                        expert_kinds[layer] |= 1U << kind;
                        m.expert_bytes[layer] += t.byte_size / geometry.model.experts;
                    }
                }
                continue;
            }
#ifdef STRIX_QWEN_CUDA_DENSE_CORE
            if (pack_dense && dense_roles.contains(t.name)) dense.add(t);
#endif
            const Target target = transcode_target(t);
            m.core += target == Target::native ? t.byte_size
                    : target == Target::q8_0 ? transcode::q8_0_bytes(elements_of(t)) : elements_of(t) * 4U;
        }
    }
    if (std::any_of(expert_kinds.begin(), expert_kinds.end(), [](unsigned kinds) { return kinds != 7U; }))
        throw std::invalid_argument("residency: missing expert tensor");
    std::size_t pack_scratch = 0;
#ifdef STRIX_QWEN_CUDA_DENSE_CORE
    if (dense.bytes) {
        m.core += dense.bytes;
        pack_scratch = dense.scratch_bytes + DenseTileBudget::converter_bytes;
    }
#endif
    const bool mtp = !config.mtp_sidecar_gguf.empty();
    if (mtp) {
        for (const auto& t : gguf::read_file(config.mtp_sidecar_gguf).tensors) m.mtp_head += t.byte_size;
        m.core += m.mtp_head;
    }
    std::size_t free_bytes = 0, total_bytes = 0;
    ck(cudaMemGetInfo(&free_bytes, &total_bytes), "memory info");
    r.card = {total_bytes, free_bytes};
    r.host = {host_available_bytes(), r.options.cold_storage_budget};
    auto& s = r.session;
    s.per_position = (geometry.model.qsa_layers() + (mtp ? 1ULL : 0ULL)) * (geometry.kv_row_bytes() + geometry.index_row_bytes());
    s.per_group = (geometry.model.qsa_layers() + (mtp ? 1ULL : 0ULL)) * qsa::kIndexDim * 4;
    s.group_size = 4;
    const RecurrentStateType planned_state = config.recurrent_state_resolved
        ? config.recurrent_state
        : (config.recurrent_state != RecurrentStateType::f32 ? config.recurrent_state : recurrent_state_policy().type);
    s.fixed = (config.decode ? 2ULL : 1ULL) *
        (recurrent_state_bytes(geometry.model.gdn_layers() * gdn::kMatrixFloats, planned_state) +
         geometry.model.gdn_layers() * geometry.gdn_conv_layer_bytes() + geometry.ple_conv_bytes());
    if (mtp && config.decode) s.fixed += geometry.model.expanded() * 2;
    s.margin = 512ULL << 20;
    s.sessions = 1;
    s.positions = config.max_positions;
    const std::uint32_t full_rows = round_up(*std::max_element(config.block_schedule.begin(), config.block_schedule.end()), 16U);
    const auto residual_bytes = config.decode_f32_residual ? std::uint64_t{cohort_plan::window_workspace_rows()} * (2U * geometry.model.expanded() + geometry.model.hidden) * sizeof(float) : 0U;
    s.scratch = scratch_estimate(full_rows) + residual_bytes + pack_scratch;
    r.block_rows = full_rows;
    s.position_scratch = [full_rows](std::uint32_t positions) {
        return qsa::workspace_bytes(std::min(full_rows, 1024U), positions) +
            std::uint64_t{positions} * qsa::kRotaryPairs * sizeof(qsa::RopeTable);
    };
    namespace rb = strix::residency;
    namespace data = strix::model_data::qwen3_8_flash_next::residency;
    const rb::HybridBudgetRule draft_rule{std::uint64_t{data::drop_draft_below_mib} << 20U,
                                          data::veto_slot_loss_permille};
    const auto without_draft = [&](rb::SessionBytes session) {
        session.per_position -= geometry.kv_row_bytes() + geometry.index_row_bytes();
        session.per_group -= qsa::kIndexDim * 4;
        if (config.decode) session.fixed -= geometry.model.expanded() * 2;
        return session;
    };
    const auto resolve = [&](const rb::Options& options) {
        return rb::resolve_with_draft(options, m, r.card, r.host, s, mtp ? without_draft(s) : s, draft_rule);
    };
    r.decision = resolve(r.options);
    if (r.decision.mode == strix::residency::Mode::tiered) {
        // the tiered route runs blocks of the exchange's rows: its scratch is smaller, so the pool is re-sized with it
        s.scratch = scratch_estimate(kTierRows) + residual_bytes + pack_scratch;
        s.position_scratch = [](std::uint32_t positions) {
            return qsa::workspace_bytes(kTierRows, positions) +
                std::uint64_t{positions} * qsa::kRotaryPairs * sizeof(qsa::RopeTable);
        };
        r.block_rows = kTierRows;
        auto forced = r.options;
        forced.mode = strix::residency::Mode::tiered;
        r.decision = resolve(forced);
    }
    if (!r.decision.draft_veto.empty()) {
        m.core -= m.mtp_head;
        m.mtp_head = 0;
        s = without_draft(s);
    }
    auto json = strix::residency::decision_json(r.decision);
    if (!json.empty() && json.back() == '}') json.pop_back();
    r.json = json + ",\"card_total_bytes\":" + std::to_string(total_bytes) + ",\"card_free_bytes\":" + std::to_string(free_bytes) +
             ",\"model_core_bytes\":" + std::to_string(m.core) + ",\"host_available_bytes\":" + std::to_string(r.host.available) +
             ",\"scratch_estimate_bytes\":" + std::to_string(s.scratch + s.position_scratch(r.decision.positions)) + ",\"block_rows\":" + std::to_string(r.block_rows) + "}";
    return r;
}

ResidencyPlan plan_residency(const Config& config) {
    return plan_residency(config, DriverGeometry{read_model_geometry(config.model_gguf)});
}

Prefill::Prefill(const Config& config) : impl_(std::make_unique<Impl>(read_model_geometry(config.model_gguf))) {
    const serve::StartupStage model_load{"model_load"};
    auto& m = *impl_;
    const auto& shape = m.geometry.model;
    if (shape.name != qx::kFlashNext.name &&
        !::strix::described_model_admitted(shape.name, ::strix::envcfg::lookup_unrecorded(::strix::kDescribedModelsSwitch)))
        throw std::runtime_error("CUDA Qwen model " + std::string(shape.name) +
            " is unqualified: opt in with " + ::strix::kDescribedModelsSwitch + "=" + std::string(shape.name));
    std::fprintf(stderr,
        "qwen cuda shape: %.*s arch %.*s hidden %u layers %u (gdn %u qsa %u) heads %u/%u gdn v %u "
        "hc rank %u experts %u top-%u ffn %u shared %u ple %ux%u base %llu\n",
        static_cast<int>(shape.name.size()), shape.name.data(), static_cast<int>(shape.architecture.size()),
        shape.architecture.data(), shape.hidden, shape.layers, shape.gdn_layers(), shape.qsa_layers(),
        shape.qsa_heads, shape.qsa_kv_heads, shape.gdn_value_heads, shape.hc_rank, shape.experts, shape.top_k,
        shape.ffn, shape.shared_ffn, shape.ple_heads, shape.ple_head_dim(),
        static_cast<unsigned long long>(shape.ple_history_hash_base));
    m.cfg = qwen_options::resolve_route(config);
    const bool h32 = m.cfg.expert_arithmetic == qwen_packs::ExpertArithmetic::h32_iq4_nl;
    if (h32) {
        const auto inventory = qwen_packs::read_model_inventory(m.cfg.model_gguf);
        m.admission = qwen_packs::admit_cuda_h32(inventory);
        if (!m.admission.pack) throw std::invalid_argument(m.admission.reason);
        qx::validate_model_geometry(inventory, m.geometry.model);
        if (m.cfg.expert_narrow || m.cfg.turbo_onfly_nvfp4 || m.cfg.prefill_allocation || m.cfg.qsa_kv_fp16)
            throw std::invalid_argument("CUDA H32 IQ4_NL requires the native pack images");
    }
    if (m.cfg.qsa_kv_fp16 && (!m.cfg.decode || m.cfg.export_state || m.cfg.forms.qsa_mma))
        throw std::invalid_argument("FP16 QSA K/V requires resident decode and FP32 attention");
    m.route_policy = *m.cfg.route_policy; // frozen before device work; no second environment lookup
    if (m.cfg.recurrent_state_resolved || m.cfg.recurrent_state != RecurrentStateType::f32) {
        m.state_type = m.cfg.recurrent_state;
        m.state_cadence = m.cfg.recurrent_state_cadence;
    } else {
        const auto policy = recurrent_state_policy();
        m.state_type = policy.type;
        m.state_cadence = policy.cadence;
    }
    m.cfg.recurrent_state = m.state_type;
    m.cfg.recurrent_state_cadence = m.state_cadence;
    m.cfg.recurrent_state_resolved = true;
    // Keep v1 state export fail-closed on f32 until the handoff wire protocol negotiates the producer state codec;
    // resident CUDA decode/serve admits typed 16-bit recurrent state (row cadence for FAST, window cadence for TURBO).
    if (m.cfg.export_state)
        require_f32_recurrent_state(m.state_type, "CUDA state export (node handoff has no producer state contract)");
    m.state_layer_floats = recurrent_state_bytes(gdn::kMatrixFloats, m.state_type) / sizeof(float);
    const auto* diagnostic_graphs = ::strix::levers::raw("STRIX_QRTX_GRAPHS");
    qwen_mtp_diagnostic::admission(config.diagnostic_bf16_mtp, m.route_policy.enabled,
        config.decode, config.export_state, !config.mtp_sidecar_gguf.empty(),
        !(diagnostic_graphs && diagnostic_graphs[0] == '0'));
    if (m.route_policy.enabled) {
        if (config.export_state) qwen_route::require_composition(true, qwen_route::Composition::node_handoff);
        if ((!config.mtp_sidecar_gguf.empty() || !config.draft_vocab.empty()) && !config.diagnostic_bf16_mtp)
            qwen_route::require_composition(true, qwen_route::Composition::mtp_sidecar);
        const auto* graphs = ::strix::levers::raw("STRIX_QRTX_GRAPHS");
        if (config.decode && !(graphs && graphs[0] == '0'))
            qwen_route::require_composition(true, qwen_route::Composition::graphs);
    }
    validate_blocks(config.block_schedule);
    if (m.route_policy.enabled)
        (void)qwen_route::layout(round_up(*std::max_element(config.block_schedule.begin(), config.block_schedule.end()), 16U), true);
    (void)plan_blocks(1, config.block_schedule, config.tail_large, config.final_block_rows);
    {
        // The start gate picks the card (declared, not excluded, with a role) and restricts the process to it. An
        // index is never an identity, so config.device cannot move work to another card.
        const auto& bound = strix::device::bind_cuda();
        if (config.device > 0 && config.device != bound.visible.ordinal)
            throw std::runtime_error("qwen cuda: device index " + std::to_string(config.device) +
                                     " is not available: the process is bound to declared device " + bound.device.id +
                                     " (select a card with --device-id or STRIX_DEVICE)");
        ck(cudaSetDevice(bound.visible.ordinal), "set device");
    }
    if (m.cfg.forms.qsa_mma) qsa::prepare_attention_mma();
    // Residency is decided before our first allocation. Fully resident (automatic when the model fits, or full): nothing
    // below this block changes, no allocation, launch or sync is added. Tiered: the experts stay in the memory-mapped GGUF,
    // the card keeps a slot pool of the hot ones, blocks are capped to the exchange's rows, the position limit may shrink.
    m.plan = plan_residency(m.cfg, m.geometry);
    if (!m.plan.decision.ok) throw std::runtime_error("expert residency: " + m.plan.decision.error);
    if (!m.plan.decision.draft_veto.empty()) {
        m.cfg.mtp_sidecar_gguf.clear();
        m.cfg.draft_vocab.clear();
    }
    const tiered::AllocationBudget budget(m.plan.card.free, m.plan.decision.budget);
    if (m.plan.decision.mode == strix::residency::Mode::tiered) {
        if (h32)
            throw std::invalid_argument("CUDA H32 IQ4_NL requires --expert-residency full (tiered host experts use A8)");
        if (m.route_policy.enabled)
            throw std::runtime_error("expert residency: tiered declines BF16 route storage (the host gather writes FP32 raw dots; "
                                     "qwen_moe.cu merge_kernel<true> reads BF16): use --expert-residency full or unset STRIX_QWEN_MOE_ROUTE_BF16");
        m.cfg.block_schedule = {kTierRows};
        m.cfg.final_block_rows = 0;
        m.cfg.max_positions = m.plan.decision.positions;
        QwenTier::Init in;
        in.parts = model_parts(m.cfg.model_gguf);
        in.tables_dir = m.cfg.tables_dir;
        in.decision = m.plan.decision;
        in.model = m.plan.model;
        in.layout = {impl_->geometry.model.hidden, impl_->geometry.model.ffn, impl_->geometry.model.top_k, impl_->geometry.model.experts, kTierRows};
        m.tier = std::make_unique<QwenTier>(std::move(in));
    }
    // Priorities change only which ready blocks the GPU schedules first, never what a kernel computes: the engine and
    // side streams (decode windows) get the highest, the prefill-overlap stream the lowest (decode first).
    if (cudaDeviceGetStreamPriorityRange(&m.stream_priority_low, &m.stream_priority_high) != cudaSuccess) {
        (void)cudaGetLastError();
        m.stream_priority_low = m.stream_priority_high = 0;
    }
    ck(cudaStreamCreateWithPriority(&m.stream, cudaStreamNonBlocking, m.stream_priority_high), "stream");
    if (config.release_by_layer) {
        ck(cudaStreamCreateWithFlags(&m.copy_stream, cudaStreamNonBlocking), "copy stream");
        m.layer_done.resize(impl_->geometry.model.layers);
        m.copy_done.resize(impl_->geometry.model.layers);
        for (std::uint32_t l = 0; l < impl_->geometry.model.layers; ++l) {
            ck(cudaEventCreateWithFlags(&m.layer_done[l], cudaEventDisableTiming), "layer event");
            ck(cudaEventCreateWithFlags(&m.copy_done[l], cudaEventDisableTiming), "copy event");
        }
    }
    {   // --all-on record, once per process: the switch is read only by the decode entries
        static const bool all_on_record = strix::spec::all_on_commit_async("STRIX_QRTX_COMMIT_ASYNC", config.decode, std::cerr);
        (void)all_on_record;
    }
    if (config.decode) {
        m.commit_tail.enabled = strix::envcfg::flag("STRIX_QRTX_COMMIT_ASYNC", false);
        const char* v = ::strix::levers::raw("STRIX_QRTX_SIDE_SHARED");
        if (!(v && v[0] == '0')) {
            ck(cudaStreamCreateWithPriority(&m.side_stream, cudaStreamNonBlocking, m.stream_priority_high), "side stream");
            ck(cudaEventCreateWithFlags(&m.side_fork, cudaEventDisableTiming), "side event");
            ck(cudaEventCreateWithFlags(&m.side_join, cudaEventDisableTiming), "side event");
        }
    }
    // The table loader uploads at most its six input files plus the small exp2 table.
    // Reserve that upper bound before entering its internal allocator.
    std::uint64_t table_bytes = 4096;
    for (const char* name : {"hard_v_exp_f32.bin", "hard_v_rsq_f32.bin", "hard_v_rcp_f32.bin",
                             "tbl_exp_pm.bin", "tbl_rsq_1_4.bin", "tbl_rcp_1_2.bin"})
        table_bytes += std::max<std::uint64_t>(8, std::filesystem::file_size(config.tables_dir + "/" + name));
    tiered::require_budget(table_bytes, "arithmetic tables");
    m.tables = am::load_tables(config.tables_dir);
    {
        std::FILE* f = std::fopen(config.rope_table.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open rope table " + config.rope_table);
        std::vector<qsa::RopeTable> cs(static_cast<std::size_t>(m.cfg.max_positions) * qsa::kRotaryPairs);
        if (std::fread(cs.data(), sizeof(qsa::RopeTable), cs.size(), f) != cs.size())
            throw std::runtime_error("rope table shorter than max_positions");
        std::fclose(f);
        m.rope = dev_alloc<qsa::RopeTable>(cs.size(), "rope");
        ck(cudaMemcpy(m.rope, cs.data(), cs.size() * sizeof(qsa::RopeTable), cudaMemcpyHostToDevice), "rope upload");
    }
    const auto t0 = Clock::now();
    { startup::Phase phase("qwen_upload_model"); m.upload_model(); }
    if (m.native_experts) qwen_route::require_composition(m.route_policy.enabled,
        qwen_route::Composition::other_weight_pack);
    { startup::Phase phase("qwen_upload_ple"); m.upload_ple(); }
    { startup::Phase phase("qwen_upload_mtp"); m.upload_mtp(); }
    { startup::Phase phase("qwen_allocate"); m.allocate(); }
    { startup::Phase phase("qwen_upload_draft"); m.upload_draft(); }
    { startup::Phase phase("qwen_session");
      m.new_session(config.session_positions ? config.session_positions : config.max_positions); }  // session 0: the single-session API
    if (m.cfg.block_fit) m.allocate_fitted_block();  // last: the block capacity takes what the fixed buffers left
    {
        const char* v = ::strix::levers::raw("STRIX_QRTX_GRAPHS");
        m.use_graphs = !(v && v[0] == '0');
        if (const char* c = ::strix::levers::raw("STRIX_QRTX_GRAPH_CACHE")) m.graph_cap = std::max<std::size_t>(1, std::strtoul(c, nullptr, 10));
        const char* t = ::strix::levers::raw("STRIX_QRTX_GRAPH_TABLE");
        m.graph_table = !(t && t[0] == '0');
        const char* ms = ::strix::levers::raw("STRIX_QRTX_MULTISEG");
        m.multiseg = !(ms && ms[0] == '0');
        m.qsa_graph = strix::envcfg::flag("STRIX_QRTX_QSA_GRAPH", true);
        m.draft_graph = strix::envcfg::flag("STRIX_QRTX_DRAFT_GRAPH", true);
    }
    if (!m.cfg.expert_trace.empty()) {
        m.trace_file = std::fopen(m.cfg.expert_trace.c_str(), "wb");
        if (!m.trace_file) throw std::runtime_error("expert trace: cannot open " + m.cfg.expert_trace);
        const std::uint32_t head[6] = {0x52545845U, 0x00003130U, impl_->geometry.model.layers, impl_->geometry.model.experts, impl_->geometry.model.top_k, 0U};  // magic "EXTR01" + 2 zero bytes
        std::fwrite(head, 4, 6, m.trace_file);
        m.use_graphs = false;  // the per-layer copies below are eager-only
    }
    // FAST gate v2 route tap (STRIX_MOE_ROUTES_OUT / _IN, STRIX_MOE_ROUTE_NULL): the tap syncs and copies per router
    // call, so decode windows run eager (a set_graphs(true) later makes the tap refuse the capture).
    if (strix::cuda::core::route_tap_active()) m.use_graphs = false;
    {
        std::size_t free_now = 0, total_now = 0;
        if (cudaMemGetInfo(&free_now, &total_now) == cudaSuccess && m.plan.card.free > free_now) m.engine_bytes = m.plan.card.free - free_now;
    }
    char buf[512];
    std::snprintf(buf, sizeof(buf), "{\"weights_gb\":%.2f,\"upload_s\":%.1f,\"block_rows\":%u,\"max_positions\":%u,"
                  "\"transcoded_tensors\":%u,\"native_experts\":%s,\"weight_pack\":\"%.*s\",\"pack_arithmetic\":\"%.*s\","
                  "\"pack_fingerprint\":\"%s\"}",
                  static_cast<double>(m.w.bytes) / 1e9, std::chrono::duration<double>(Clock::now() - t0).count(), m.cap,
                  m.cfg.max_positions, m.transcoded, m.native_experts ? "true" : "false",
                  static_cast<int>(m.admission.pack->id.size()), m.admission.pack->id.data(),
                  static_cast<int>(m.admission.pack->arithmetic.size()), m.admission.pack->arithmetic.data(),
                  qwen_packs::hex64(m.admission.fingerprint).c_str());
    m.describe = buf;
    if (!m.qsa_output_weight_plans.empty()) {
        m.describe.pop_back();
        m.describe += ",\"qsa_output_weight_plans\":" + weight::tensor_launch_plans_json(m.qsa_output_weight_plans) + "}";
    }
    if (m.state_type != RecurrentStateType::f32) {
        m.describe.pop_back();
        m.describe += std::string(",\"recurrent_state\":\"") + recurrent_state_type_name(m.state_type) +
            "\",\"recurrent_state_cadence\":\"" + recurrent_state_cadence_name(m.state_cadence) + "\"}";
    }
    if (!m.block_fit_note.empty()) {  // only when the fit reduced the capacity: other receipts keep their bytes
        m.describe.pop_back();
        m.describe += ",\"block_fit\":\"" + m.block_fit_note + "\"}";
    }
    if (m.route_policy.enabled) {
        const auto id = numerical_identity();
        char identity_hash[17];
        std::snprintf(identity_hash, sizeof(identity_hash), "%016llx", static_cast<unsigned long long>(id.hash));
        m.describe.pop_back();
        m.describe += ",\"moe_route_storage\":\"" + std::string(id.storage) +
            "\",\"prefill_identity\":\"" + std::string(id.prefill) +
            "\",\"decode_identity\":\"" + std::string(id.decode) +
            "\",\"target_identity\":\"" + identity_hash + "\",\"qualification\":\"unqualified\"" +
            ",\"rawdot_row_bytes\":" + std::to_string(qwen_route::row_bytes(true)) +
            ",\"rawdot_capacity_bytes\":" + std::to_string(qwen_route::layout(m.cap, true).bytes) + "}";
    }
    if (config.prefill_allocation) {
        m.describe.pop_back();
        m.describe += ",\"prefill_lowbit_allocation\":" + std::to_string(config.prefill_allocation->identity()) +
            ",\"prefill_lowbit_nvfp4_tensors\":" + std::to_string(m.prefill_lowbit_images.size()) + "}";
    }
    if (config.turbo_onfly_nvfp4) {
        m.describe.pop_back();
        m.describe += std::string(",\"turbo_weights\":\"") +
            (config.turbo_pack.empty() ? "onfly-nvfp4-rtn-g16" : "converted-nvfp4") + "\",\"turbo_arithmetic\":\"" +
            std::string(strix::cuda::core::nvfp4_a8::kArithmeticId) + "\",\"turbo_tensors\":" +
            std::to_string(m.onfly_tensors) + ",\"turbo_source_bytes\":" + std::to_string(m.onfly_source_bytes) +
            ",\"turbo_image_bytes\":" + std::to_string(m.onfly_image_bytes) + ",\"turbo_convert_s\":" +
            std::to_string(m.onfly_seconds) + "}";
    }
}

void Prefill::set_image_rows(const std::uint16_t* rows, std::uint64_t total_rows, std::uint32_t width,
                             std::span<const cuda_core::ImageRowSplice::Span> spans, std::uint32_t token) {
    set_image_rows(0, rows, total_rows, width, spans, token);
}

void Prefill::set_rotary_rows(std::span<const std::array<std::int64_t, 3>> positions, const std::array<std::uint8_t, 32>& axis,
                              std::uint64_t until) {
    set_rotary_rows(0, positions, axis, until);
}

void Prefill::set_image_rows(SessionId session, const std::uint16_t* rows, std::uint64_t total_rows, std::uint32_t width,
                             std::span<const cuda_core::ImageRowSplice::Span> spans, std::uint32_t token) {
    auto& m = *impl_;
    auto& S = m.session(session);
    if (S.window_open || S.prefilling) throw std::logic_error("set_image_rows() with an open window or a chunk in flight");
    if (!spans.empty() && width != impl_->geometry.model.hidden) throw std::invalid_argument("image rows: width differs from the model's hidden size");
    if (spans.empty() && !S.image) return;
    auto& im = m.session_image(S);
    im.rows.set(rows, total_rows, impl_->geometry.model.hidden, std::vector<cuda_core::ImageRowSplice::Span>(spans.begin(), spans.end()), token,
                m.cfg.max_positions, m.stream);
    if (!im.active()) S.image.reset();
}

void Prefill::set_rotary_rows(SessionId session, std::span<const std::array<std::int64_t, 3>> positions,
                              const std::array<std::uint8_t, 32>& axis, std::uint64_t until) {
    auto& m = *impl_;
    auto& S = m.session(session);
    if (S.window_open || S.prefilling) throw std::logic_error("set_rotary_rows() with an open window or a chunk in flight");
    if (S.image && S.image->rope) {  // drop a previous gathered table
        ck(cudaStreamSynchronize(m.stream), "rotary rows clear");
        m.commit_tail.synced();
        m.mtp_inflight = false;
        ck(cudaFree(S.image->rope), "rotary rows free");
        S.image->rope = nullptr;
        S.image->rope_until = 0;
    }
    if (positions.empty() || until == 0) {
        if (S.image && !S.image->active()) S.image.reset();
        return;
    }
    // Graphs stay on: blocks below `until` run eager on the gathered table (RopeRowsBlock), later rows are native bit for
    // bit and replay the native graphs. MTP drafts keep the native table and token embeddings, so over an image span they
    // only change which drafts are proposed; the target verifies every token.
    auto& im = m.session_image(S);
    try {
        im.rope = static_cast<qsa::RopeTable*>(
            cuda_core::gather_rotary_rows(m.rope, sizeof(qsa::RopeTable), m.cfg.max_positions, positions, axis, m.stream));
    } catch (...) {
        if (!im.active()) S.image.reset();
        throw;
    }
    im.rope_until = std::min<std::uint64_t>(until, m.cfg.max_positions);
}

std::uint64_t Prefill::image_bytes(std::uint64_t image_rows, bool rotary) const {
    const std::uint64_t positions = impl_->cfg.max_positions;
    std::uint64_t bytes = image_rows * impl_->geometry.model.hidden * sizeof(std::uint16_t);  // ImageRowSplice::set
    // gather_rotary_rows: the table (max_positions rows of 32 pairs) and, while it is built, the per-row positions
    if (rotary) bytes += positions * 32U * sizeof(qsa::RopeTable) + positions * 3U * sizeof(std::int64_t);
    return bytes;
}

std::uint64_t Prefill::image_boundary(SessionId session) const {
    const auto& S = impl_->session(session);
    return S.image ? S.image->boundary() : 0U;
}

void Prefill::drop_image(SessionId session) noexcept {
    try {
        auto& S = impl_->session(session);
        if (!S.image) return;
        (void)cudaStreamSynchronize(impl_->stream);  // no launch of this session still reads its rows or table
        impl_->commit_tail.synced();
        impl_->mtp_inflight = false;
        S.image.reset();
    } catch (...) {}
}

std::uint32_t Prefill::hidden_size() const noexcept { return static_cast<std::uint32_t>(impl_->geometry.model.hidden); }
std::uint32_t Prefill::layer_count() const noexcept { return impl_->geometry.model.layers; }
std::uint32_t Prefill::stream_count() const noexcept { return impl_->geometry.model.hc_streams; }
std::uint32_t Prefill::vocab_size() const noexcept { return impl_->geometry.model.vocab; }

ResidentTable Prefill::embed_table() const {
    const auto& m = *impl_;
    const auto* ptr = static_cast<const std::uint8_t*>(m.w.get("token_embd.weight"));
    std::uint32_t ggml_type = 8U;
    for (const auto& t : m.info.tensors)
        if (t.name == "token_embd.weight") { ggml_type = t.ggml_type; break; }
    return {ptr, m.geometry.model.vocab, m.geometry.model.hidden, ggml_type};
}

ResidentTable Prefill::head_table() const {
    const auto& m = *impl_;
    if (!m.cfg.decode) throw std::logic_error("head_table() needs Config::decode");
    const auto* ptr = static_cast<const std::uint8_t*>(m.w.get("output.weight"));
    std::uint32_t ggml_type = 8U;
    for (const auto& t : m.info.tensors)
        if (t.name == "output.weight") { ggml_type = t.ggml_type; break; }
    return {ptr, m.geometry.model.vocab, m.geometry.model.hidden, ggml_type};
}

void Prefill::set_tap_observer(SessionId session, TapObserver* observer) {
    auto& m = *impl_;
    auto& s = m.session(session);
    if (s.window_open || s.prefilling || m.cohort_open)
        throw std::logic_error("set_tap_observer() with an open window or a chunk in flight");
    if (s.tap_observer == observer) return;
    if (m.stream) {
        ck(cudaStreamSynchronize(m.stream), "set_tap_observer sync");
        m.commit_tail.synced();
        m.mtp_inflight = false;
    }
    m.drop_session_graphs(session);
    s.tap_observer = observer;
}

Prefill::~Prefill() = default;
const weight::WeightMap& Prefill::weight_map() const noexcept { return impl_->source_weights; }
const std::vector<weight::LegacyConversion>& Prefill::weight_conversions() const noexcept { return impl_->source_conversions; }

std::string Prefill::describe() const {
    if (!impl_->cfg.diagnostic_bf16_mtp) return impl_->describe;
    auto out=impl_->describe;out.pop_back();
    return out + ",\"diagnostic_bf16_mtp\":\"unqualified\",\"drafter_identity\":\"cuda-qwen-mtp-q8-production-v1\",\"sidecar_binding\":\"engine-local-path-and-vocab\",\"target_weight_bytes\":" + std::to_string(impl_->w.bytes) +
        ",\"sidecar_weight_bytes\":" + std::to_string(impl_->mw.bytes) + ",\"single_weight_owner\":true}";
}

void Prefill::Impl::tier_step_end(std::uint64_t filled) { tier->after_step(stream, filled); }
bool Prefill::tiered() const { return impl_->tier != nullptr; }
std::string Prefill::residency_json() const { return impl_->plan.json; }
std::string Prefill::residency_receipt_json() const {
    if (!impl_->tier) return "{\"expert_residency\":\"full\"}";
    return impl_->tier->receipt_json();
}
MoeRowsPolicy Prefill::moe_rows() const { return moe_rows_policy(impl_->cfg.moe_real_rows, impl_->tier != nullptr); }
std::string_view Prefill::weight_pack_id() const { return impl_->admission.pack->id; }
bool Prefill::native_experts() const { return impl_->native_experts; }
std::string Prefill::moe_rows_receipt_json() const {
    const auto& m = *impl_;
    const auto p = moe_rows_policy(m.cfg.moe_real_rows, m.tier != nullptr);
    const auto b = [](bool v) { return v ? std::string("true") : std::string("false"); };
    return "{\"requested\":" + b(p.requested) + ",\"effective\":" + b(p.effective) + ",\"reason\":\"" + p.reason +
           "\",\"real_row_windows\":" + std::to_string(m.moe_real_row_windows) + ",\"padding_rows_skipped\":" +
           std::to_string(m.moe_padding_rows_skipped) + ",\"padded_windows\":" + std::to_string(m.moe_padded_windows) + "}";
}
std::uint64_t Prefill::card_budget_bytes() const {
    // a cap the plan used (flag, environment or device profile) or the tiered route: the engine was sized to it
    return impl_->plan.decision.cap_source != "card" || impl_->tier ? impl_->plan.decision.budget : 0ULL;
}
std::uint64_t Prefill::engine_device_bytes() const { return impl_->engine_bytes; }

qwen_route::Identity Prefill::numerical_identity() const {
    return qwen_options::numerical_identity(impl_->cfg);
}
qwen_route::Policy Prefill::route_storage_policy() const { return impl_->route_policy; }

void Prefill::Impl::run_block(const Segment* seg, std::uint32_t count, std::uint32_t pad) {
    if (tier_prefill_failure) {
        for (std::uint32_t i = 0; i < count; ++i) poison(*seg[i].s);
        throw std::runtime_error("prefill: tiered exchange is poisoned; recreate engine");
    }
    if (count > 1U)  // one gathered table and one splice per block: rows under an image prompt's overrides run alone
        for (std::uint32_t i = 0; i < count; ++i)
            if (image_below(seg[i])) throw std::logic_error("run_block: image prompt rows share a block with another session");
    NvtxScope nv;
    const qwen_turbo_mode::TurboScope turbo_scope(!window && !cfg.turbo_namespace.empty());
    StageProf sp(stream, window, pad);
    const RopeRowsBlock rope_rows_block(*this, seg, count);  // image prompt rows: eager blocks only (null for text runs)
    // TURBO onfly: decode windows (every row count, so a session's bits never depend on its cohort) read the NVFP4
    // images; prefill blocks keep Q8_0. No registration (exact / FAST): no route changes.
    std::uint32_t rows = 0;  // all rows of the block
    for (std::uint32_t i = 0; i < count; ++i) {
        if (seg[i].s->target_identity != qwen_options::numerical_identity(cfg).hash)
            throw std::logic_error("Qwen session target identity mismatch");
        rows += seg[i].rows;
    }
    const bool lowbit_prompt = cfg.prefill_allocation && ::strix::qwen::prefill_lowbit::cuda_dense_rows(window, rows);
#ifdef STRIX_QWEN_CUDA_DENSE_CORE
    const dn::TileScope tiles(window && dense_tiles.scratch ? &dense_tiles : nullptr);
#endif
    const dn::OnflyScope onfly(window ? cfg.turbo_onfly_nvfp4 : lowbit_prompt,
                               window ? &decode_onfly_images : &prefill_lowbit_images);
    if (trace_file && rows > trace_cap) {
        ck(cudaStreamSynchronize(stream), "expert trace grow");
        if (trace_host) ck(cudaFreeHost(trace_host), "expert trace free");
        ck(cudaHostAlloc(&trace_host, std::uint64_t{rows} * geometry.model.layers * geometry.model.top_k * 4, cudaHostAllocDefault), "expert trace alloc");
        trace_cap = rows;
    }
    if (pad > rows) ck(cudaMemsetAsync(ids, 0, std::uint64_t{pad} * 4, stream), "ids clear");
    // Routed rows of a decode window: its real rows. The padding rows of a 9..15-row window (token 0 over stale
    // attention-core rows, never read back) would otherwise route top-k on row-varying garbage and stream those experts'
    // bytes (a 9-row window then pays about the 16-row MoE), and a non-finite padding row would set the window-wide CSR
    // failure word. Each row's routed chain does not depend on the other rows (windows are batch-invariant; 1..8-row
    // windows already route exactly their rows), so the real rows' bits are unchanged. Prefill blocks and the tiered
    // path keep `pad`.
    const std::uint32_t moe_rows = moe_block_rows(moe_rows_policy(cfg.moe_real_rows, tier != nullptr), window, rows, pad);
    const bool f32_residual = window && cfg.decode_f32_residual;
    // Opt-in (default off until live RTX parity/perf gate): unlock FAST MMA on wide decode windows and fuse decode
    // MoE commit/combine/inject (bit-identical) without altering EXACT/FAST defaults.
    static const bool window_mma = strix::envcfg::flag("STRIX_QRTX_WINDOW_MMA", false);
    static const bool decode_fuse = strix::envcfg::flag("STRIX_QRTX_DECODE_FUSE", false);
    const bool observed = nvtx_on() || after_layer || trace_file || ::strix::cuda::core::route_tap_active();
    const bool inject_at_commit = !window && moe::commit_injection_requested() &&
        moe_slot_merge::CommitInjection::admits(moe_rows, pad, window, tier != nullptr, route_policy.enabled, observed);
    const bool window_inject_at_commit = window && decode_fuse &&
        moe_slot_merge::CommitInjection::admits_window(moe_rows, pad, tier != nullptr, route_policy.enabled, f32_residual, observed);
    if (window) {  // verify_cohort packs every segment into the same contiguous pinned input.
        ck(cudaMemcpyAsync(ids, ids_pinned, std::uint64_t{rows} * sizeof(*ids), cudaMemcpyHostToDevice, stream), "window ids");
    } else {
        for (std::uint32_t i = 0; i < count; ++i)
            ck(cudaMemcpyAsync(ids + seg[i].offset, seg[i].tokens, std::uint64_t{seg[i].rows} * 4, cudaMemcpyHostToDevice, stream), "ids");
    }
    nv.push("embed");
    hc::token_embedding(w.get("token_embd.weight"), ids, pad, emb, stream);
    for (std::uint32_t i = 0; i < count; ++i)  // image prompt: positions inside a span take the session's provided rows
        if (const SessionImage* im = seg[i].s->image.get(); im && im->rows.active())
            im->rows.apply(seg[i].p0, seg[i].rows, seg[i].tokens, emb + seg[i].offset * geometry.model.hidden, stream);
    if (f32_residual) hc::hyper_expand(emb, pad, wide_a_f32, stream);
    else hc::hyper_expand(emb, pad, wide_a, stream);
    nv.pop();
    std::uint16_t* wide = wide_a;
    std::uint16_t* wide_next = wide_b;
    float* wide_f32 = wide_a_f32;
    float* wide_next_f32 = wide_b_f32;
    const auto mix = [&](const void* norm, const void* inject_w, const hc::HcPacked& packed, float* router_input = nullptr) {
        hc::HcMixArgs a;
        a.input = wide;
        a.norm = static_cast<const float*>(norm);
        a.inject = static_cast<const float*>(inject_w);
        a.packed = packed;
        a.rows = pad;
        a.normalized = normalized;
        a.injection = injection;
        a.output = hidden;
        // Default: FAST form on run()'s prefill blocks only; STRIX_QRTX_WINDOW_MMA=1 also unlocks hc_mma on cohort
        // decode windows above decode_rows_max() (where hc_mix_rows cannot run and exact scalar FMA under-occupies).
        a.mma = cfg.forms.hc_mma && (!window || (window_mma && pad > ::strix::cuda::core::decode_rows_max() && !f32_residual));
        a.inject_exp = hc_inject_exp;
        a.workspace_layout = hc::HcWorkspaceLayout::automatic;
        if (f32_residual) hc::hc_mix_f32(a, wide_f32, router_input, tables, stream);
        else hc::hc_mix(a, tables, stream);
        executed_forms.hc_mma |= a.mma;
    };
    const auto inject = [&](const std::uint16_t* value) {
        if (f32_residual) {
            hc::inject(wide_f32, value, injection, pad, wide_next_f32, stream);
            std::swap(wide_f32, wide_next_f32);
        } else {
            hc::inject(wide, value, injection, pad, wide_next, stream);
            std::swap(wide, wide_next);
        }
    };
    for (std::uint32_t l = 0; l < geometry.model.layers; ++l) {
        if (l == 1) {
            sp.begin(StageProf::kPle);
            // PLE (one-based layer 2): host hashing, device gather from the mapped table, key/value projections, tail
            for (std::uint32_t i = 0; i < count; ++i)
                pm::ple_history_hash_rows(ple_contract, seg[i].tokens, seg[i].rows, seg[i].p0, seg[i].s->ngram,
                                  ple_ids_host + std::uint64_t{seg[i].offset} * pm::kPleHeads);
            ck(cudaMemcpyAsync(ple_ids, ple_ids_host, std::uint64_t{rows} * pm::kPleHeads * 8, cudaMemcpyHostToDevice, stream),
               "ple ids");
            pm::launch_ple_gather(ple_table_type, ple_table_dev, ple_table_rows, ple_ids, rows, ple_rows, pm::kPleWidth, ple_status, stream);
            if (cfg.forms.ple_a8 && !window) {
                // FAST ple_a8 (qwen-cuda-ple-a8-v1): both projections read the same gathered rows, so they are two
                // segments of ONE shared dense A8 projection (one quantize, one launch); verify/step windows stay exact.
                dn::Site ps;
                ps.store = dn::Store::f32;
                ps.width = pm::kPleWidth;
                ps.segments = 2;
                ps.segment[0] = {w.get("blk.1.ple_key.weight"), pm::kExpanded, ple_keys, pm::kExpanded};
                ps.segment[1] = {w.get("blk.1.ple_value.weight"), pm::kHidden, ple_values, pm::kHidden};
                ck(dn::quantize_project(stream, ps, rows, dn::Input::bf16, ple_rows, pm::kPleWidth, codes, deltas, cap), "ple a8");
                executed_forms.ple_a8 = true;
            } else {
                pm::launch_ple_project(ple_rows, pm::kPleWidth, rows, w.get("blk.1.ple_key.weight"), pm::kPleWidth,
                                       pm::kExpanded, ple_keys, pm::kExpanded, stream);
                pm::launch_ple_project(ple_rows, pm::kPleWidth, rows, w.get("blk.1.ple_value.weight"), pm::kPleWidth,
                                       pm::kHidden, ple_values, pm::kHidden, stream);
            }
            // the tail carries the session's PLE conv history: per session, on its rows
            for (std::uint32_t i = 0; i < count; ++i) {
                const std::uint64_t off = seg[i].offset;
                const auto tail = [&](auto* residual) {
                    using Stream = std::remove_pointer_t<decltype(residual)>;
                    pm::PleTailArgsT<Stream> ta{};
                    ta.keys = ple_keys + off * pm::kExpanded; ta.key_stride = pm::kExpanded;
                    ta.values = ple_values + off * pm::kHidden; ta.value_stride = pm::kHidden;
                    ta.input = residual + off * geometry.model.expanded(); ta.input_stride = geometry.model.expanded();
                    ta.output = residual + off * geometry.model.expanded(); ta.output_stride = geometry.model.expanded();
                    ta.conv_state = seg[i].s->ple_conv;
                    if (table_mode) { ta.conv_state = nullptr; ta.conv_state_slot = &seg_table[i].ple_conv; }
                    ta.norm_key = static_cast<const float*>(w.get("blk.1.ple_norm_key.weight"));
                    ta.norm_query = static_cast<const float*>(w.get("blk.1.ple_norm_query.weight"));
                    ta.norm_conv = static_cast<const float*>(w.get("blk.1.ple_norm_conv.weight"));
                    ta.conv = static_cast<const float*>(w.get("blk.1.ple_conv1d.weight"));
                    ta.gates = ple_gates + off * 4;
                    ta.rows = seg[i].rows;
                    ta.epsilon = 1e-6F;
                    pm::launch_ple_tail(ta, tables, stream);
                };
                if (f32_residual) tail(wide_f32);
                else tail(wide);
            }
            sp.end();
        }
        nv.push("hc");
        sp.begin(StageProf::kHc);
        mix(lw[l].p[k_hc_attn_norm], lw[l].p[k_hc_attn_inject], hc_attn[l]);
        sp.end();
        nv.pop();
        // block_input tap for layer t = l - 1: `hidden` holds the collapsed [pad][hidden] BF16 input of layer l.
        // Capture strictly the live seg[i].rows of each segment (never padding rows).
        if (l > 0U) {
            for (std::uint32_t i = 0; i < count; ++i) {
                if (auto* obs = seg[i].s->tap_observer; obs && obs->tap_block_input() && obs->taps(l - 1U)) {
                    obs->capture(l - 1U, hidden + std::uint64_t{seg[i].offset} * geometry.model.hidden,
                                 seg[i].p0, seg[i].rows, sizeof(std::uint16_t), true, window, stream);
                }
            }
        }
        if (!geometry.model.is_qsa(l)) {
            // gated delta net: qkv||z (A8), core, ssm_out (A8)
            const auto o = geometry.model.gdn_ordinal(l);
            float* base = window ? win_rows + std::uint64_t{o} * window_stride * gdn_stride : gdn_rows;
            const gdn::Rows gr{base, base + geometry.gdn_offset_z(), base + geometry.gdn_offset_beta(), base + geometry.gdn_offset_gate(), base + geometry.gdn_offset_core(), gdn_stride};
            dn::Site in;
            in.store = dn::Store::f32_round_bf16;
            in.width = geometry.model.hidden;
            in.segments = 2;
            in.segment[0] = {lw[l].p[k_attn_qkv_weight], gdn::kConvWidth, gr.qkv, gdn_stride};
            in.segment[1] = {lw[l].p[k_attn_gate_weight], gdn::kValueWidth, gr.z, gdn_stride};
            nv.push("dense_qkv");
            sp.begin(StageProf::kDenseQkv);
            ck(dn::quantize_project(stream, in, pad, dn::Input::bf16, hidden, geometry.model.hidden, codes, deltas, cap), "gdn in");
            sp.end();
            nv.pop();
            nv.push("gdn");
            sp.begin(StageProf::kGdn);
            gdn::Weights gw{static_cast<const float*>(lw[l].p[k_ssm_beta_weight]), static_cast<const float*>(lw[l].p[k_ssm_alpha_weight]),
                            static_cast<const float*>(lw[l].p[k_ssm_conv1d_weight]), static_cast<const float*>(lw[l].p[k_ssm_dt_bias]),
                            static_cast<const float*>(lw[l].p[k_ssm_a]), static_cast<const float*>(lw[l].p[k_ssm_norm_weight])};
            // the recurrence and conv history are the session's: one multi-segment launch per step (each grid slice one
            // session, row-wise steps over all rows), or per session on its rows
            if (window && multiseg && count > 1 && count <= kMaxStepRows) {
                gdn::Segments sg;
                sg.n = count;
                for (std::uint32_t i = 0; i < count; ++i) {
                    SessionState& ss = *seg[i].s;
                    auto& x = sg.s[i];
                    x.row = seg[i].offset;
                    x.count = seg[i].rows;
                    if (table_mode) {
                        x.conv = gdn::DevRef<std::uint16_t>{nullptr, &seg_table[i].gdn_conv, std::uint64_t{o} * gdn::kConvStateHalfs};
                        x.state_in = gdn::DevRef<float>{nullptr, &seg_table[i].gdn_state, std::uint64_t{o} * state_layer_floats};
                        x.state_out = gdn::DevRef<float>{nullptr, &seg_table[i].gdn_other, std::uint64_t{o} * state_layer_floats};
                    } else {
                        x.conv = gdn::DevRef<std::uint16_t>{ss.gdn_conv + o * gdn::kConvStateHalfs};
                        x.state_in = gdn::DevRef<float>{ss.gdn_state + o * state_layer_floats};
                        x.state_out = gdn::DevRef<float>{ss.gdn_other + o * state_layer_floats};
                    }
                }
                gdn::launch_core_multi(hidden, geometry.model.hidden, gr, sg, win_raw + std::uint64_t{o} * window_stride * gdn::kConvWidth, gdn_scratch,
                    gw, tables, stream, gdn_tuning());
            } else
            for (std::uint32_t i = 0; i < count; ++i) {
                const std::uint64_t off = seg[i].offset;
                SessionState& ss = *seg[i].s;
                float* sb = base + off * gdn_stride;
                const gdn::Rows grs{sb, sb + geometry.gdn_offset_z(), sb + geometry.gdn_offset_beta(), sb + geometry.gdn_offset_gate(), sb + geometry.gdn_offset_core(), gdn_stride};
                if (window && uses_gdn_replay(seg, count)) {
                    // The prologue stages the slot directory and saves the taps.
                    // Both graph and eager launches resolve the same four images.
                    const auto raw = win_raw + std::uint64_t{o} * window_stride * gdn::kConvWidth;
                    const strix::cuda::recur::DecodeRow row{hidden, grs.qkv, grs.z, grs.qkv, grs.beta, grs.gate, grs.core, raw};
                    const strix::ops::recur::DecodeRowStrides strides{geometry.model.hidden, gdn_stride, gdn_stride, gdn_stride,
                        gdn_stride, gdn_stride, gdn::kConvWidth, gdn::kValueWidth};
                    const strix::cuda::recur::DecodeWeights weights{gw.beta, gw.alpha, gw.dt, gw.a, gw.conv, gw.norm,
                        gw.qk_l2_epsilon, gw.rms_epsilon};
                    const auto step = gdn::bind_replay_layer(geometry.gdn_replay, *gdn_replay, row, strides, o, state_type);
                    static const bool recur_native_flag = strix::envcfg::flag("STRIX_CUDA_RECUR_NATIVE_MATH", true);
                    const bool fast_or_turbo = cfg.forms.hc_mma || cfg.forms.mtp_mma || cfg.forms.qsa_mma ||
                                               cfg.forms.moe_mma || cfg.forms.ple_a8 || !cfg.turbo_namespace.empty() ||
                                               cfg.turbo_onfly_nvfp4;
                    const auto recur_math = (fast_or_turbo && recur_native_flag)
                        ? strix::cuda::core::chain::Math::native
                        : strix::cuda::core::chain::Math::gfx1151_v1;
                    ck(strix::cuda::recur::enqueue_decode_replay_step(geometry.gdn_replay, std::bit_ceil(seg[i].rows),
                        weights, step, tables, stream, recur_math),
                        "GDN replay step");
                } else if (window && table_mode)
                    gdn::launch_core_split_ref(hidden + off * geometry.model.hidden, geometry.model.hidden, grs, seg[i].rows,
                        gdn::DevRef<std::uint16_t>{nullptr, &seg_table[i].gdn_conv, std::uint64_t{o} * gdn::kConvStateHalfs},
                        gdn::DevRef<float>{nullptr, &seg_table[i].gdn_state, std::uint64_t{o} * state_layer_floats},
                        gdn::DevRef<float>{nullptr, &seg_table[i].gdn_other, std::uint64_t{o} * state_layer_floats},
                        win_raw + (std::uint64_t{o} * window_stride + off) * gdn::kConvWidth, gdn_scratch, gw, tables, stream,
                        nullptr, gdn_tuning());
                else if (window)
                    gdn::launch_core_split(hidden + off * geometry.model.hidden, geometry.model.hidden, grs, seg[i].rows, ss.gdn_conv + o * gdn::kConvStateHalfs,
                        ss.gdn_state + o * state_layer_floats, ss.gdn_other + o * state_layer_floats,
                        win_raw + (std::uint64_t{o} * window_stride + off) * gdn::kConvWidth, gdn_scratch, gw, tables, stream,
                        nullptr, gdn_tuning());
                else
                    gdn::launch_core(hidden + off * geometry.model.hidden, geometry.model.hidden, grs, seg[i].rows, ss.gdn_conv + o * gdn::kConvStateHalfs,
                                     ss.gdn_state + o * state_layer_floats, gdn_scratch, gw, tables, stream, nullptr,
                                     gdn_tuning());
            }
            sp.end();
            nv.pop();
            nv.push("dense_out");
            sp.begin(StageProf::kDenseOut);
            dn::Site out;
            out.store = dn::Store::bf16;
            out.width = gdn::kValueWidth;
            out.segments = 1;
            out.segment[0] = {lw[l].p[k_ssm_out_weight], geometry.model.hidden, step_out, geometry.model.hidden};
            ck(dn::quantize_project(stream, out, pad, dn::Input::f32, gr.core, gdn_stride, codes, deltas, cap), "gdn out");
            sp.end();
            nv.pop();
        } else {
            dn::Site in;
            in.store = dn::Store::f32_round_bf16;
            in.width = geometry.model.hidden;
            in.segments = 3;
            in.segment[0] = {lw[l].p[k_attn_q_weight], qsa::kQGateWidth, q_gate, qsa::kQGateWidth};
            in.segment[1] = {lw[l].p[k_attn_k_weight], qsa::kKvWidth, qk, qsa::kKvWidth};
            in.segment[2] = {lw[l].p[k_attn_v_weight], qsa::kKvWidth, qv, qsa::kKvWidth};
            nv.push("dense_qkv");
            sp.begin(StageProf::kDenseQkv);
            ck(dn::quantize_project(stream, in, pad, dn::Input::bf16, hidden, geometry.model.hidden, codes, deltas, cap), "qsa in");
            sp.end();
            nv.pop();
            nv.push("qsa");
            sp.begin(StageProf::kQsa);
            if (qsa_cut) qsa_cut(l);
            else if (qsa_dev_shape) qsa_layer_dev(l, seg, count);
            else qsa_layer(l, seg, count);
            sp.end();
            nv.pop();
            nv.push("dense_out");
            sp.begin(StageProf::kDenseOut);
            dn::Site out;
            out.store = dn::Store::bf16;
            out.width = qsa::kAttnWidth;
            out.segments = 1;
            out.segment[0] = {lw[l].p[k_attn_output_weight], geometry.model.hidden, step_out, geometry.model.hidden};
            ck(lw[l].qsa_output(stream, out, pad, dn::Input::f32, attn_out, qsa::kAttnWidth, codes, deltas, cap), "qsa out");
            sp.end();
            nv.pop();
        }
        nv.push("hc");
        sp.begin(StageProf::kHc);
        inject(step_out);
        mix(lw[l].p[k_hc_ffn_norm], lw[l].p[k_hc_ffn_inject], hc_ffn[l], f32_residual ? router_f32 : nullptr);
        sp.end();
        nv.pop();
        nv.push("moe_route");
        sp.begin(StageProf::kMoeRoute);
        const auto* router_weights = static_cast<const float*>(lw[l].p[k_ffn_gate_inp_weight]);
        if (f32_residual) hc::route_logits(router_f32, router_weights, moe_rows, logits, stream);
        else hc::route_logits(hidden, router_weights, moe_rows, logits, stream);
        hc::route_select(logits, moe_rows, geometry.model.top_k, true, tables, routes, route_w, stream);
        strix::cuda::core::route_tap(l, moe_rows, geometry.model.top_k, geometry.model.experts, routes, route_w, stream);  // inactive: one cached test
        sp.end();
        nv.pop();
        if (trace_file) ck(cudaMemcpyAsync(trace_host + std::uint64_t{l} * rows * geometry.model.top_k, routes, std::uint64_t{rows} * geometry.model.top_k * 4,
                                           cudaMemcpyDeviceToHost, stream), "expert trace");
        dn::SharedExpert sw;
        sw.gate_q8 = lw[l].p[k_ffn_gate_shexp_weight];
        sw.up_q8 = lw[l].p[k_ffn_up_shexp_weight];
        sw.down_q8 = lw[l].p[k_ffn_down_shexp_weight];
        sw.scalar = static_cast<const float*>(lw[l].p[k_ffn_gate_inp_shexp_weight]);
        // Decode windows: the shared expert runs on the side stream while the routed MoE runs here (disjoint scratch: the
        // shared expert owns codes/deltas/shared_ws/shared_out until the join before the combine). Same kernels, same bits.
        const bool side = window && side_stream;
        if (side) {
            ck(cudaEventRecord(side_fork, stream), "side fork");
            ck(cudaStreamWaitEvent(side_stream, side_fork, 0), "side wait");
        }
        nv.push("moe_shared");
        sp.begin(StageProf::kMoeShared);
        ck(dn::shared_expert(side ? side_stream : stream, pad, sw, hidden, geometry.model.hidden, shared_ws, 2U * geometry.model.shared_ffn, shared_out, geometry.model.hidden, codes, deltas,
                             cap, tables), "shared expert");
        sp.end();
        nv.pop();
        if (side) ck(cudaEventRecord(side_join, side_stream), "side join");
        moe::Rows mr;
        mr.input = {hidden, geometry.model.hidden * 2};
        mr.routes = {routes, geometry.model.top_k * 4};
        mr.route_weights = {route_w, geometry.model.top_k * 4};
        mr.codes = {moe_codes, geometry.model.hidden};
        mr.deltas = {moe_deltas, geometry.model.hidden / 32 * 4};
        mr.sums = {moe_sums, geometry.model.hidden / 32 * 4};
        mr.status = {moe_status, 16};
        mr.intermediates = {moe_inter, geometry.model.top_k * 2 * geometry.model.ffn * 4};
        mr.accumulation = {moe_acc, geometry.model.hidden * 4};
        mr.down_codes = {moe_dcodes, geometry.model.top_k * geometry.model.ffn};
        mr.down_deltas = {moe_ddeltas, geometry.model.top_k * geometry.model.ffn / 32 * 4};
        mr.down_sums = {moe_dsums, geometry.model.top_k * geometry.model.ffn / 32 * 4};
        mr.route_bf16 = route_policy.enabled;
        mr.rawdot_capacity = route_policy.enabled ? qwen_route::layout(cap, true).bytes : 0U;
        mr.rawdots = {moe_raw, qwen_route::row_bytes(route_policy.enabled)};
        mr.output = {routed_out, geometry.model.hidden * 2};
        mr.csr = csr;
        moe::Weights ew;
        ew.arithmetic = expert_arithmetic_for(cfg, window, moe_rows);  // per regime (TURBO: int8 on large prefill blocks)
        ew.decode_tile = cfg.expert_decode_tile;
        ew.wide_tile = cfg.expert_wide_tile;
        ew.wide_min_avg = cfg.expert_wide_min_rows;
        ew.native_math = cfg.forms.hc_mma || cfg.forms.mtp_mma || cfg.forms.qsa_mma || cfg.forms.moe_mma ||
                         cfg.forms.ple_a8 || !cfg.turbo_namespace.empty() || cfg.turbo_onfly_nvfp4;
        ew.gate_type = lw[l].gate_type;
        ew.down_type = lw[l].down_type;
        ew.gate = static_cast<const std::uint8_t*>(lw[l].p[k_ffn_gate_exps_weight]);
        ew.up = static_cast<const std::uint8_t*>(lw[l].p[k_ffn_up_exps_weight]);
        ew.down = static_cast<const std::uint8_t*>(lw[l].p[k_ffn_down_exps_weight]);
        if (lowbit_prompt && ::strix::qwen::prefill_lowbit::cuda_expert_rows(rows) && prefill_lowbit_int8 && !tier && !route_policy.enabled &&
            !cfg.forms.moe_mma && allocated_prefill[l].routed_experts && moe::gsq_types(ew))
            ew.arithmetic = qwen_packs::ExpertArithmetic::gsq_i8_turbo;
        const bool moe_mma_arg = cfg.forms.moe_mma && (!window || window_mma);
        const bool fused_commit_inject = inject_at_commit || window_inject_at_commit;
        nv.push("moe_routed");
        sp.begin(StageProf::kMoeRouted);
        if (!tier) {
            // FAST form: prefill blocks by default (or wide decode windows with STRIX_QRTX_WINDOW_MMA=1; qwen_moe.cu
            // keeps <= 8 rows on decode rows kernels and accurately reports whether MMA dispatched).
            // With window_inject_at_commit && side, wait_before_commit joins side_stream right before commit_inject_kernel
            // so shared_expert still overlaps prologue/routed/merge while fusing commit + combine + inject.
            const moe_slot_merge::CommitInjection post{shared_out, wide, injection, wide_next};
            executed_forms.moe_mma |= moe::enqueue(mr, moe_rows, geometry.model.hidden, ew, tables, nullptr, stream,
                                                    moe_mma_arg, fused_commit_inject ? &post : nullptr,
                                                    (window_inject_at_commit && side) ? side_join : nullptr);
        } else {
            // Tiered: the prologue reads the real ids; publish maps them to slots (misses -> the zero slot) and hands the
            // misses to the host; the routed kernels run on the slot routes; gather brings the host raw dots back.
            moe::enqueue_prologue(mr, pad, geometry.model.hidden, stream);
            tier->publish(l, rows, pad, routes, tier_routes, moe_codes, moe_deltas, moe_sums, stream);
            mr.routes = {tier_routes, geometry.model.top_k * 4};
            executed_forms.moe_mma |= moe::enqueue_routed(mr, pad, ew, tables, stream, moe_mma_arg);
            tier->wait_gather(rows, moe_raw, mr.rawdots.stride, moe_status, mr.status.stride, csr.summary, stream);
            if (!window) {
                // Latch the pre-combine summary before the next prologue clears
                // it. The exchange's sticky dead word suppresses later publishes
                // and gathers even while the CPU is still handling a timeout.
                // Per-layer export must check before each handoff. Otherwise
                // the first possible publication is at the block boundary.
                try {
                    auto* failure = csr.summary;
                    if (!after_layer) {
                        failure = &tier->exchange().dev().state->dead;
                        moe_sticky_kernel<<<1, 32, 0, stream>>>(csr.summary, nullptr, 0, 0, failure);
                        ck(cudaGetLastError(), "prefill MoE sticky");
                    }
                    if (after_layer || l + 1U == geometry.model.layers) {
                        std::uint32_t bits = 0;
                        ck(cudaMemcpyAsync(&bits, failure, sizeof(bits), cudaMemcpyDeviceToHost, stream), "prefill MoE status");
                        ck(cudaStreamSynchronize(stream), "prefill MoE status");
                        tier_prefill_failure |= bits;
                        if (tier_prefill_failure) throw std::runtime_error("prefill: tiered expert worker or watchdog failure");
                    }
                } catch (...) {
                    tier_prefill_failure |= 8U;
                    for (std::uint32_t i = 0; i < count; ++i) poison(*seg[i].s);
                    throw;
                }
            }
            moe::enqueue_combine(mr, pad, nullptr, stream);
        }
        executed_moe_route_bf16 |= mr.route_bf16;
        sp.end();
        nv.pop();
        if (window) {
            moe_sticky_kernel<<<1, 32, 0, stream>>>(csr.summary, moe_status, 4, moe_rows, moe_sticky);
            ck(cudaGetLastError(), "moe sticky");
        }
        if (side && !window_inject_at_commit) ck(cudaStreamWaitEvent(stream, side_join, 0), "side join wait");
        if (fused_commit_inject) {
            std::swap(wide, wide_next);
        } else if (window && decode_fuse && !f32_residual) {
            nv.push("hc");
            sp.begin(StageProf::kHc);
            hc::combine_inject(wide, shared_out, routed_out, injection, pad, wide_next, stream);
            std::swap(wide, wide_next);
            sp.end();
            nv.pop();
        } else {
            nv.push("hc");
            sp.begin(StageProf::kHc);
            hc::combine(shared_out, routed_out, pad, combined, stream);
            inject(combined);
            sp.end();
            nv.pop();
        }
        if (l == geometry.model.layers - 1U) {
            if (f32_residual) hc::draft_tap(wide_f32, pad, tap, stream);
            else ck(cudaMemcpyAsync(window ? tap : block_tap(), wide, std::uint64_t{pad} * geometry.model.expanded() * 2,
                                    cudaMemcpyDeviceToDevice, stream), "tap");
        }
        // post_mix tap for layer l (stream0 / mean): `wide` (or `wide_f32`) holds [pad][streams * hidden] after MLP inject.
        for (std::uint32_t i = 0; i < count; ++i) {
            if (auto* obs = seg[i].s->tap_observer; obs && !obs->tap_block_input() && obs->taps(l)) {
                const void* src = f32_residual
                    ? static_cast<const void*>(wide_f32 + std::uint64_t{seg[i].offset} * geometry.model.expanded())
                    : static_cast<const void*>(wide + std::uint64_t{seg[i].offset} * geometry.model.expanded());
                obs->capture(l, src, seg[i].p0, seg[i].rows,
                             f32_residual ? sizeof(float) : sizeof(std::uint16_t), false, window, stream);
            }
        }
        if (after_layer) after_layer(l);
    }
    final_wide = wide;
    final_wide_f32 = f32_residual ? wide_f32 : nullptr;
    ck(cudaGetLastError(), "block launches");
    if (trace_file) {
        ck(cudaStreamSynchronize(stream), "expert trace sync");
        const std::uint32_t head[3] = {0U, trace_step++, rows};
        std::fwrite(head, 4, 3, trace_file);
        std::vector<std::uint16_t> ids(std::uint64_t{rows} * geometry.model.layers * geometry.model.top_k);
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::uint32_t l = 0; l < geometry.model.layers; ++l)
                for (std::uint32_t k = 0; k < geometry.model.top_k; ++k)
                    ids[(std::uint64_t{r} * geometry.model.layers + l) * geometry.model.top_k + k] =
                        static_cast<std::uint16_t>(trace_host[(std::uint64_t{l} * rows + r) * geometry.model.top_k + k]);
        std::fwrite(ids.data(), 2, ids.size(), trace_file);
        std::fflush(trace_file);
    }
}

void Prefill::Impl::qsa_core(std::uint32_t l, const Segment& seg) {
    const std::uint64_t r = seg.offset;
    const qsa::RowBuffers rb{hidden + r * geometry.model.hidden, q_gate + r * qsa::kQGateWidth, qk + r * qsa::kKvWidth, qv + r * qsa::kKvWidth,
                             index_q + r * qsa::kIndexQWidth, index_k + r * qsa::kIndexDim, attn_out + r * qsa::kAttnWidth};
    const auto qw = qsa_weights(l);
    const auto o = geometry.model.qsa_ordinal(l);
    SessionState& ss = *seg.s;
    const qsa::LayerState st{ss.kv[o], ss.raw_index[o], ss.pooled[o], &ss.pooled_valid[o], cfg.qsa_kv_fp16};
    qsa::layer_core_prepared(rb, seg.rows, seg.p0, qw, st, rope, tables, qws, stream, cfg.forms.qsa_mma && !window);
    executed_forms.qsa_mma |= cfg.forms.qsa_mma && !window && seg.rows != 0;
}

void Prefill::Impl::qsa_layer(std::uint32_t l, const Segment* seg, std::uint32_t count) {
    if (!(window && multiseg && count > 1 && count <= kMaxStepRows)) {
        for (std::uint32_t i = 0; i < count; ++i) qsa_core(l, seg[i]);
        return;
    }
    const qsa::RowBuffers rb{hidden, q_gate, qk, qv, index_q, index_k, attn_out};
    const auto qw = qsa_weights(l);
    const auto o = geometry.model.qsa_ordinal(l);
    qsa::SegmentState st[kMaxStepRows];
    for (std::uint32_t i = 0; i < count; ++i) {
        if (i > 0 && seg[i].offset != seg[i - 1].offset + seg[i - 1].rows) throw std::logic_error("qsa_layer: segments not contiguous");
        SessionState& ss = *seg[i].s;
        st[i] = qsa::SegmentState{seg[i].rows, seg[i].p0, qsa::LayerState{ss.kv[o], ss.raw_index[o], ss.pooled[o], &ss.pooled_valid[o], cfg.qsa_kv_fp16}};
    }
    if (seg[0].offset != 0) throw std::logic_error("qsa_layer: segments must start at row 0");
    qsa::layer_core_multi(rb, st, count, qw, rope, tables, qws, stream);
}

qsa::LayerWeights Prefill::Impl::qsa_weights(std::uint32_t l) const {
    return qsa::LayerWeights{static_cast<const std::uint16_t*>(lw[l].p[k_indexer_q_proj_weight]),
                             static_cast<const std::uint16_t*>(lw[l].p[k_indexer_k_proj_weight]),
                             static_cast<const float*>(lw[l].p[k_attn_q_norm_weight]),
                             static_cast<const float*>(lw[l].p[k_attn_k_norm_weight]),
                             static_cast<const float*>(lw[l].p[k_indexer_q_norm_weight]),
                             static_cast<const float*>(lw[l].p[k_indexer_k_norm_weight])};
}

void Prefill::Impl::qsa_layer_dev(std::uint32_t l, const Segment* seg, std::uint32_t count) {
    for (std::uint32_t i = 0; i < count; ++i)
        if (seg[i].offset != (i == 0 ? 0U : seg[i - 1].offset + seg[i - 1].rows)) throw std::logic_error("qsa_layer_dev: segments not contiguous");
    const qsa::RowBuffers rb{hidden, q_gate, qk, qv, index_q, index_k, attn_out};
    qsa::layer_core_device(rb, qsa_maps + geometry.model.qsa_ordinal(l), *qsa_dev_shape, qsa_weights(l), rope, tables, qws, stream);
}

void Prefill::Impl::qsa_replay_maps(const Segment* seg, std::uint32_t count) {
    for (std::uint32_t o = 0; o < geometry.model.qsa_layers(); ++o) {
        qsa::SegmentState st[kMaxStepRows];
        for (std::uint32_t i = 0; i < count; ++i) {
            SessionState& ss = *seg[i].s;
            st[i] = qsa::SegmentState{seg[i].rows, seg[i].p0, qsa::LayerState{ss.kv[o], ss.raw_index[o], ss.pooled[o], &ss.pooled_valid[o], cfg.qsa_kv_fp16}};
        }
        qsa::prepare_replay(st, count, qws, qsa_maps_pinned[o]);
    }
}

Timing Prefill::run(const std::vector<std::uint32_t>& tokens, std::uint64_t position, const Sink& sink, const RunOptions& options) {
    return run(0, tokens, position, sink, options);
}

Timing Prefill::run(SessionId session, const std::vector<std::uint32_t>& tokens, std::uint64_t position, const Sink& sink,
                    const RunOptions& options) {
    auto& m = *impl_;
    auto& S = m.session(session);
    if (m.cohort_open) throw std::logic_error("run() with an open decode window");
    if (S.prefilling || m.pre_session) throw std::logic_error("run() while an overlapped prefill chunk is in flight");
    if (position > tokens.size() || position == 0) throw std::invalid_argument("prefill position out of range");
    if (position > S.capacity) throw std::invalid_argument("prompt longer than the session's capacity");
    const auto plan = plan_blocks(position, m.cfg.block_schedule,
        options.tail_large.value_or(m.cfg.tail_large),
        options.final_block_rows.value_or(m.cfg.final_block_rows));
    auto* trace = options.trace;
    // Stream callbacks timestamp observed completion without host synchronization or CUDA API calls.
    // They exist only for traced requests and finish before run returns.
    const auto mark_stream = [&](cudaStream_t stream, const char* stage, std::uint64_t id,
                                 const std::string& name, std::uint64_t first, std::uint64_t rows, std::uint64_t bytes) {
        if (!trace) return;
        struct Mark { qwen_prefill_trace::Trace* trace; std::string stage, name; std::uint64_t id, first, rows, bytes; };
        auto* mark = new Mark{trace, stage, name, id, first, rows, bytes};
        const auto status = cudaLaunchHostFunc(stream, [](void* data) {
            std::unique_ptr<Mark> p(static_cast<Mark*>(data));
            try { p->trace->mark(p->stage, p->id, p->name, p->first, p->rows, p->bytes); }
            catch (...) { p->trace->drop(); }
        }, mark);
        if (status != cudaSuccess) { delete mark; ck(status, "trace callback"); }
    };
    struct TraceDrain {
        Impl& m; bool active;
        ~TraceDrain() { if (active) { cudaStreamSynchronize(m.stream); if (m.copy_stream) cudaStreamSynchronize(m.copy_stream); } }
    } drain{m, trace != nullptr};
    const auto emit = [&](const Piece& p) {
        if (!trace) { sink(p); return; }
        trace->mark("piece", static_cast<std::uint64_t>(p.data-m.host)+1, p.component, p.first, p.count, p.bytes);
        Piece copy = p;
        copy.trace_id = static_cast<std::uint64_t>(p.data-m.host)+1;
        sink(copy);
    };
    // the block buffers are rewritten: a deferred MTP call of another session runs first; this session's is discarded
    m.mtp_on(qmd::Use::engine_block, S, true);
    const auto t0 = Clock::now();
    Timing timing;
    m.executed_forms = {};
    m.executed_moe_route_bf16 = false;
    // fresh state
    for (std::uint32_t o = 0; o < impl_->geometry.model.qsa_layers(); ++o) {
        ck(cudaMemsetAsync(S.kv[o], 0, position * impl_->geometry.kv_row_bytes(), m.stream), "kv clear");
        ck(cudaMemsetAsync(S.raw_index[o], 0, position * impl_->geometry.index_row_bytes(), m.stream), "index clear");
    }
    ck(cudaMemsetAsync(S.gdn_state, 0, m.state_bytes(impl_->geometry.model.gdn_layers()), m.stream), "gdn clear");
    for (auto& v : S.pooled_valid) v = 0;
    S.mtp_pooled_valid = 0;
    ck(cudaMemsetAsync(S.gdn_conv, 0, impl_->geometry.model.gdn_layers() * impl_->geometry.gdn_conv_layer_bytes(), m.stream), "conv clear");
    ck(cudaMemsetAsync(S.ple_conv, 0, impl_->geometry.ple_conv_bytes(), m.stream), "ple conv clear");
    // release per layer only when the state leaves the device at all
    const bool by_layer = m.cfg.release_by_layer && m.cfg.export_state;
    std::uint64_t p0 = 0;
    std::size_t k = 0;
    std::uint8_t* out = m.host;
    const std::uint8_t* held = nullptr;
    S.ngram[0] = S.ngram[1] = 0;
    m.tap_begin_sequence(S, position);
    while (p0 < position) {
        const auto rows = plan[k];
        mark_stream(m.stream, "block_start", k, {}, p0, rows, 0);
        const auto tb = Clock::now();
        const auto compute = [&] {
            mark_stream(m.stream, "compute_start", k, {}, p0, rows, 0);
            const Segment seg{&S, tokens.data() + p0, p0, rows, 0};
            m.run_block(&seg, 1, std::max<std::uint32_t>(16U, round_up(rows, 8U)));
            if (S.held && p0 + rows == position)  // decode: h_{position-1} seeds the first draft chain
                ck(cudaMemcpyAsync(S.held, m.block_tap() + std::uint64_t{rows - 1} * impl_->geometry.model.expanded(), impl_->geometry.model.expanded() * 2, cudaMemcpyDeviceToDevice, m.stream), "held");
            mark_stream(m.stream, "compute_end", k, {}, p0, rows, 0);
            if (m.mtp && p0+rows == position) {
                const auto pairs = position-1-p0;
                const auto row_bytes = by_layer ? 0 : std::uint64_t{rows}*(impl_->geometry.model.qsa_layers() * (impl_->geometry.kv_row_bytes() + impl_->geometry.index_row_bytes()));
                const auto held_id = static_cast<std::uint64_t>(out-m.host)+row_bytes+pairs*(impl_->geometry.kv_row_bytes() + impl_->geometry.index_row_bytes())+1;
                mark_stream(m.stream, "gpu_ready", held_id, "mtp.held", 0, 0, impl_->geometry.model.expanded()*2);
            }
        };
        struct Pending { std::string name; std::uint64_t first, count; std::uint8_t* data; std::uint64_t bytes; bool fixed = false; const void* dev = nullptr; };
        std::vector<Pending> pend;
        const bool last_block = p0 + rows == position;
        if (by_layer) {
            // Per layer l of every block: the block's QSA rows of l; in the last block also GDN l's recurrent matrix +
            // conv slices (final after it) and the PLE conv after layer 1. D2H on copy_stream after layer_done[l]; an
            // emitter thread hands them over while the next layers compute.
            std::vector<std::vector<Pending>> per(impl_->geometry.model.layers);
            std::atomic<int> launched{-1};
            m.after_layer = [&](std::uint32_t l) {
                const auto copy = [&](const std::string& name, bool fixed_piece, std::uint64_t first, std::uint64_t count,
                                      const void* src, std::uint64_t bytes) {
                    per[l].push_back({name, first, count, out, bytes, fixed_piece, src});
                    out += bytes;
                };
                if (impl_->geometry.model.is_qsa(l)) {
                    const auto o = impl_->geometry.model.qsa_ordinal(l);
                    const auto layer = std::to_string(l);
                    copy("kv.L" + layer, false, p0, rows, S.kv[o] + p0 * impl_->geometry.kv_row_halfs(), std::uint64_t{rows} * impl_->geometry.kv_row_bytes());
                    copy("index.L" + layer, false, p0, rows, S.raw_index[o] + p0 * impl_->geometry.model.index_head_dim, std::uint64_t{rows} * impl_->geometry.index_row_bytes());
                } else if (last_block) {
                    const auto g = impl_->geometry.model.gdn_ordinal(l);
                    const std::uint64_t mb = m.state_bytes(1), cb = std::uint64_t{gdn::kConvStateHalfs} * 2;
                    copy("recurrent_matrix", true, g * mb, 0, S.gdn_state + std::uint64_t{g} * m.state_layer_floats, mb);
                    copy("gdn_convolution", true, g * cb, 0, S.gdn_conv + std::uint64_t{g} * gdn::kConvStateHalfs, cb);
                }
                if (l == 1 && last_block) copy("ple_convolution", true, 0, 0, S.ple_conv, impl_->geometry.ple_conv_bytes());
                for (const auto& p : per[l])
                    mark_stream(m.stream, "gpu_ready", static_cast<std::uint64_t>(p.data-m.host)+1,
                        p.name, p.first, p.count, p.bytes);
                ck(cudaEventRecord(m.layer_done[l], m.stream), "layer done");
                ck(cudaStreamWaitEvent(m.copy_stream, m.layer_done[l], 0), "copy wait");
                for (const auto& p : per[l]) {
                    ck(cudaMemcpyAsync(p.data, p.dev, p.bytes, cudaMemcpyDeviceToHost, m.copy_stream), "layer d2h");
                    mark_stream(m.copy_stream, "d2h_done", static_cast<std::uint64_t>(p.data-m.host)+1,
                        p.name, p.first, p.count, p.bytes);
                }
                ck(cudaEventRecord(m.copy_done[l], m.copy_stream), "copy done");
                launched.store(static_cast<int>(l), std::memory_order_release);
            };
            std::exception_ptr emit_error;
            std::thread emitter([&] {
                try {
                    for (std::uint32_t l = 0; l < impl_->geometry.model.layers; ++l) {
                        while (launched.load(std::memory_order_acquire) < static_cast<int>(l)) std::this_thread::yield();
                        if (launched.load(std::memory_order_acquire) >= static_cast<int>(impl_->geometry.model.layers)) return;  // aborted
                        ck(cudaEventSynchronize(m.copy_done[l]), "layer copy");
                        for (const auto& p : per[l]) emit(Piece{p.fixed, p.name, p.first, p.count, p.data, p.bytes});
                    }
                } catch (...) { emit_error = std::current_exception(); }
            });
            try {
                compute();
            } catch (...) {
                launched.store(static_cast<int>(impl_->geometry.model.layers), std::memory_order_release);
                emitter.join();
                m.after_layer = nullptr;
                throw;
            }
            emitter.join();
            m.after_layer = nullptr;
            if (emit_error) std::rethrow_exception(emit_error);
        } else {
        compute();
        // the block's rows of every row component, D2H into the staging, then to the sink
        if (m.cfg.export_state) {
        if (trace) {
            auto* dest = out;
            for (std::uint32_t o = 0; o < impl_->geometry.model.qsa_layers(); ++o) {
                mark_stream(m.stream, "gpu_ready", static_cast<std::uint64_t>(dest-m.host)+1,
                    "kv.L"+std::to_string(impl_->geometry.model.full_interval*o+impl_->geometry.model.full_interval-1U), p0, rows, std::uint64_t{rows} * impl_->geometry.kv_row_bytes());
                dest += std::uint64_t{rows} * impl_->geometry.kv_row_bytes();
            }
            for (std::uint32_t o = 0; o < impl_->geometry.model.qsa_layers(); ++o) {
                mark_stream(m.stream, "gpu_ready", static_cast<std::uint64_t>(dest-m.host)+1,
                    "index.L"+std::to_string(impl_->geometry.model.full_interval*o+impl_->geometry.model.full_interval-1U), p0, rows, std::uint64_t{rows} * impl_->geometry.index_row_bytes());
                dest += std::uint64_t{rows} * impl_->geometry.index_row_bytes();
            }
        }
        for (std::uint32_t o = 0; o < impl_->geometry.model.qsa_layers(); ++o) {
            const auto layer = std::to_string(impl_->geometry.model.full_interval * o + impl_->geometry.model.full_interval - 1U);
            const auto kb = std::uint64_t{rows} * impl_->geometry.kv_row_bytes();
            ck(cudaMemcpyAsync(out, S.kv[o] + p0 * impl_->geometry.kv_row_halfs(), kb, cudaMemcpyDeviceToHost, m.stream), "kv d2h");
            mark_stream(m.stream, "d2h_done", static_cast<std::uint64_t>(out-m.host)+1, {}, 0, 0, 0);
            pend.push_back({"kv.L" + layer, p0, rows, out, kb});
            out += kb;
        }
        for (std::uint32_t o = 0; o < impl_->geometry.model.qsa_layers(); ++o) {
            const auto layer = std::to_string(impl_->geometry.model.full_interval * o + impl_->geometry.model.full_interval - 1U);
            const auto ib = std::uint64_t{rows} * impl_->geometry.index_row_bytes();
            ck(cudaMemcpyAsync(out, S.raw_index[o] + p0 * impl_->geometry.model.index_head_dim, ib, cudaMemcpyDeviceToHost, m.stream), "index d2h");
            mark_stream(m.stream, "d2h_done", static_cast<std::uint64_t>(out-m.host)+1, {}, 0, 0, 0);
            pend.push_back({"index.L" + layer, p0, rows, out, ib});
            out += ib;
        }
        }
        }
        if (m.mtp) {
            const std::uint64_t last = std::min<std::uint64_t>(p0 + rows, position - 1);  // pairs i in [p0, last)
            if (last > p0) {
                const auto n = static_cast<std::uint32_t>(last - p0);
                for (std::uint32_t r = 0; r < n; ++r) m.next_host[r] = tokens[p0 + r + 1];
                ck(cudaMemcpyAsync(m.mtp_next, m.next_host.data(), std::uint64_t{n} * 4, cudaMemcpyHostToDevice, m.stream), "mtp next");
                const auto mwts = m.mtp_weights();
                mark_stream(m.stream, "mtp_compute_start", k, {}, p0, n, 0);
                pm::launch_mtp_cache_rows(mwts, pm::MtpRounding{.mma = m.cfg.forms.mtp_mma}, m.block_tap(), m.mtp_next, n, p0, S.mtp_kv, S.mtp_index, m.mtp_ws,
                                          m.mtp_status, m.tables, m.stream);
                m.executed_forms.mtp_mma |= m.cfg.forms.mtp_mma;
                mark_stream(m.stream, "mtp_compute_end", k, {}, p0, n, 0);
                if (m.cfg.export_state) {
                const auto kb = std::uint64_t{n} * impl_->geometry.kv_row_bytes(), ib = std::uint64_t{n} * impl_->geometry.index_row_bytes();
                mark_stream(m.stream, "gpu_ready", static_cast<std::uint64_t>(out-m.host)+1, "mtp.kv", p0, n, kb);
                mark_stream(m.stream, "gpu_ready", static_cast<std::uint64_t>(out-m.host)+kb+1, "mtp.index", p0, n, ib);
                ck(cudaMemcpyAsync(out, S.mtp_kv + p0 * impl_->geometry.kv_row_halfs(), kb, cudaMemcpyDeviceToHost, m.stream), "mtp kv d2h");
                mark_stream(m.stream, "d2h_done", static_cast<std::uint64_t>(out-m.host)+1, {}, 0, 0, 0);
                pend.push_back({"mtp.kv", p0, n, out, kb});
                out += kb;
                ck(cudaMemcpyAsync(out, S.mtp_index + p0 * impl_->geometry.model.index_head_dim, ib, cudaMemcpyDeviceToHost, m.stream), "mtp index d2h");
                mark_stream(m.stream, "d2h_done", static_cast<std::uint64_t>(out-m.host)+1, {}, 0, 0, 0);
                pend.push_back({"mtp.index", p0, n, out, ib});
                out += ib;
                }
            }
            if (p0 + rows == position && m.cfg.export_state) {  // held row h_{p-1}: the tap of the last row
                ck(cudaMemcpyAsync(out, m.block_tap() + std::uint64_t{rows - 1} * impl_->geometry.model.expanded(), impl_->geometry.model.expanded() * 2, cudaMemcpyDeviceToHost, m.stream), "held");
                mark_stream(m.stream, "d2h_done", static_cast<std::uint64_t>(out-m.host)+1, {}, 0, 0, 0);
                held = out;
                out += impl_->geometry.model.expanded() * 2;
            }
        }
        mark_stream(m.stream, "block_end", k, {}, p0, rows, 0);
        ck(cudaStreamSynchronize(m.stream), "block");
        m.commit_tail.synced();
        m.mtp_inflight = false;
        timing.executed_forms = m.executed_forms;
        timing.executed_moe_route_bf16 = m.executed_moe_route_bf16;
        const double bs = std::chrono::duration<double>(Clock::now() - tb).count();
        timing.block_s.push_back(bs);
        if (k == 0) timing.first_block_s = bs;
        for (const auto& p : pend) emit(Piece{false, p.name, p.first, p.count, p.data, p.bytes});
        p0 += rows;
        if (S.tap_observer) S.tap_observer->commit_through(p0);
        ++k;
    }
    // fixed blob pieces (offsets inside each component)
    const auto fixed = [&](const char* name, const void* dev, std::uint64_t bytes, bool device = true) {
        if (device) {
            mark_stream(m.stream, "gpu_ready", static_cast<std::uint64_t>(out-m.host)+1, name, 0, 0, bytes);
            ck(cudaMemcpyAsync(out, dev, bytes, cudaMemcpyDeviceToHost, m.stream), "fixed d2h");
            mark_stream(m.stream, "d2h_done", static_cast<std::uint64_t>(out-m.host)+1, name, 0, 0, bytes);
        } else {
            if (trace) trace->mark("gpu_ready", static_cast<std::uint64_t>(out-m.host)+1, name, 0, 0, bytes);
            std::memcpy(out, dev, bytes);
            if (trace) trace->mark("d2h_done", static_cast<std::uint64_t>(out-m.host)+1, name, 0, 0, bytes);
        }
        ck(cudaStreamSynchronize(m.stream), "fixed");
        emit(Piece{true, name, 0, 0, out, bytes});
        out += bytes;
    };
    if (!m.cfg.export_state) {  // decode-only session: nothing leaves the device
        if (m.tier) m.tier_step_end(position);
        else ck(cudaStreamSynchronize(m.stream), "prefill");
        m.commit_tail.synced();
        m.mtp_inflight = false;
        timing.rows = position;
        timing.total_s = std::chrono::duration<double>(Clock::now() - t0).count();
        S.length = position;
        return timing;
    }
    if (!m.cfg.release_by_layer) {  // else sent per layer with the last block (release_by_layer)
        fixed("recurrent_matrix", S.gdn_state, m.state_bytes(impl_->geometry.model.gdn_layers()));
        fixed("gdn_convolution", S.gdn_conv, impl_->geometry.model.gdn_layers() * impl_->geometry.gdn_conv_layer_bytes());
        fixed("ple_convolution", S.ple_conv, impl_->geometry.ple_conv_bytes());
    }
    fixed("ngram_history", S.ngram, 8, false);
    // the session's position word holds the last processed position (node exports: 63 after 64 rows, 1030 after 1031)
    const std::uint64_t last_position = position - 1;
    fixed("position_history", &last_position, 8, false);
    if (held) emit(Piece{true, "mtp.held", 0, 0, held, impl_->geometry.model.expanded() * 2});
    timing.rows = position;
    S.length = position;
    timing.total_s = std::chrono::duration<double>(Clock::now() - t0).count();
    if (m.tier) m.tier_step_end(position);
    return timing;
}

StepResult Prefill::step(const std::uint32_t* tokens, std::uint32_t rows, std::uint64_t position, bool want_logits) {
    auto r = verify(tokens, rows, position, want_logits);
    commit(rows);
    return r;
}

void Prefill::commit(std::uint32_t keep) {
    if (keep == 0) throw std::invalid_argument("commit keep out of range");  // single-session API: 1 <= keep <= rows
    commit_cohort({keep});
}

// One session of the open cohort window keeps rows [window_position, window_position + keep). Its window rows sit at
// window_offset in the shared window scratch (win_rows, win_raw, ple_keys, tap).
void Prefill::Impl::commit_one(SessionState& s, std::uint32_t keep) {
    s.window_open = false;
    const std::uint64_t off = s.window_offset;
    if (keep < s.window_rows) {
        // GDN: replay the kept rows from S0 (same ascending-row arithmetic) into the other buffer; conv/PLE histories and
        // the n-gram word from their pre-window values plus the kept rows. QSA rows beyond keep are overwritten later.
        // K9G leaves the same prepared rows and raw captures for this state-only continuation.
        for (std::uint32_t o = 0; o < geometry.model.gdn_layers(); ++o) {
            float* base = win_rows + (std::uint64_t{o} * window_stride + off) * gdn_stride;
            const gdn::Rows gr{base, base + geometry.gdn_offset_z(), base + geometry.gdn_offset_beta(), base + geometry.gdn_offset_gate(), base + geometry.gdn_offset_core(), gdn_stride};
            gdn::launch_commit_replay(gr, keep, s.gdn_state + o * state_layer_floats, s.gdn_other + o * state_layer_floats,
                win_raw + (std::uint64_t{o} * window_stride + off) * gdn::kConvWidth, s.conv_before + o * gdn::kConvStateHalfs,
                s.gdn_conv + o * gdn::kConvStateHalfs, gdn_scratch, tables, stream, gdn_tuning());
        }
        pm::launch_ple_conv_rollback(s.ple_before, ple_keys + off * pm::kExpanded, pm::kExpanded, keep, s.ple_conv, stream);
        s.ngram[0] = s.ngram_before[0];
        s.ngram[1] = s.ngram_before[1];
        pm::ple_history_hash_rows(ple_contract, s.window_tokens.data(), keep, s.window_position, s.ngram, ple_ids_host);
    }
    std::swap(s.gdn_state, s.gdn_other);
    if (s.held) {
        // MTP teacher cache rows of the committed pairs: (h_{L-1}, w_0) at L-1 and (h_{L+j}, w_{j+1}) at L+j, j < keep-1;
        // they replace any draft rows written at those positions. Then h_{L+keep-1} seeds the next chain.
        const std::uint64_t wb = geometry.model.expanded() * 2;
        ck(cudaMemcpyAsync(teacher_hidden, s.held, wb, cudaMemcpyDeviceToDevice, stream), "teacher h");
        if (keep > 1)
            ck(cudaMemcpyAsync(teacher_hidden + geometry.model.expanded(), tap + off * geometry.model.expanded(), (keep - 1) * wb, cudaMemcpyDeviceToDevice, stream), "teacher taps");
        std::memcpy(teacher_next_pinned + off, s.window_tokens.data(), std::uint64_t{keep} * 4);
        ck(cudaMemcpyAsync(teacher_next, teacher_next_pinned + off, std::uint64_t{keep} * 4, cudaMemcpyHostToDevice, stream), "teacher next");
        // in pieces of <= 8 rows: the decode-shaped cache-row kernels (rows <= 8) at every keep, so a 9..16-row copy
        // window writes the same MTP cache bits as two narrow windows (the rows are independent: one position each)
        for (std::uint32_t r0 = 0; r0 < keep; r0 += 8U)
            pm::launch_mtp_cache_rows(mtp_weights(), pm::MtpRounding{}, teacher_hidden + std::uint64_t{r0} * geometry.model.expanded(), teacher_next + r0,
                std::min(8U, keep - r0), s.window_position - 1 + r0, s.mtp_kv, s.mtp_index, mtp_ws, mtp_status, tables, stream);
        s.mtp_pooled_valid = std::min<std::uint32_t>(s.mtp_pooled_valid, static_cast<std::uint32_t>((s.window_position - 1) / qsa::kRatio));
        ck(cudaMemcpyAsync(s.held, tap + (off + keep - 1) * geometry.model.expanded(), wb, cudaMemcpyDeviceToDevice, stream), "held");
    }
    s.length = s.window_position + keep;
    if (cfg.diagnostic_bf16_mtp)
        for (auto& v : s.pooled_valid) v = std::min(v, static_cast<std::uint32_t>(s.length / qsa::kRatio));
}

// keep == 0: the window never happened for this session (exact undo): GDN S0 is still current (the window wrote the other
// buffer), the conv / PLE histories come back from the window snapshots, the n-gram word from before the window. QSA and
// MTP cache rows at positions >= the window's are rewritten before they are read again; the pooled-key caches are
// clamped as commit() does.
void Prefill::Impl::undo_one(SessionState& s) {
    s.window_open = false;
    ck(cudaMemcpyAsync(s.gdn_conv, s.conv_before, geometry.model.gdn_layers() * geometry.gdn_conv_layer_bytes(), cudaMemcpyDeviceToDevice, stream), "conv undo");
    ck(cudaMemcpyAsync(s.ple_conv, s.ple_before, geometry.ple_conv_bytes(), cudaMemcpyDeviceToDevice, stream), "ple undo");
    s.ngram[0] = s.ngram_before[0];
    s.ngram[1] = s.ngram_before[1];
    if (s.window_position > 0)
        s.mtp_pooled_valid = std::min<std::uint32_t>(s.mtp_pooled_valid, static_cast<std::uint32_t>((s.window_position - 1) / qsa::kRatio));
    s.length = s.window_position;
    if (cfg.diagnostic_bf16_mtp)
        for (auto& v : s.pooled_valid) v = std::min(v, static_cast<std::uint32_t>(s.length / qsa::kRatio));
}

// A session whose state can no longer be trusted (failure mid-window): it needs a new prefill (verify rejects length 0).
void Prefill::Impl::poison(SessionState& s) noexcept {
    s.ngram[0] = s.ngram_before[0];
    s.ngram[1] = s.ngram_before[1];
    s.window_open = false;
    s.length = 0;
    tap_begin_sequence(s, 0);
}

void Prefill::commit_cohort(const std::vector<std::uint32_t>& keep) {
    auto& m = *impl_;
    if (!m.cohort_open) throw std::logic_error("commit() without an open window");
    if (keep.size() != m.cohort.size()) throw std::invalid_argument("commit_cohort: one keep count per cohort entry");
    for (std::size_t i = 0; i < keep.size(); ++i)
        if (keep[i] > m.cohort[i]->window_rows) throw std::invalid_argument("commit keep out of range");
    // the window closes whatever happens below; a failure part-way poisons the sessions not yet committed
    std::vector<SessionState*> members;
    members.swap(m.cohort);
    m.cohort_open = false;
    std::size_t done = 0;
    try {
        // the teacher-next H2D copies read each session's window_tokens (pageable): stream-ordered, staged at the call
        for (; done < keep.size(); ++done) {
            if (keep[done] == 0) m.undo_one(*members[done]);
            else m.commit_one(*members[done], keep[done]);
        }
        // Async tail (opt-in): teacher_next_pinned is disjoint per cohort member and idle at commit entry (verify_cohort
        // always synchronises before returning), so the H2D DMA is genuinely pinned and stream-ordered. The next draft or
        // verify window queues behind it on this stream; a device fault in the tail surfaces at the next stream query/sync.
        if (m.commit_tail.after_commit()) ck(cudaStreamSynchronize(m.stream), "commit");
        else ck(cudaGetLastError(), "commit enqueue");
        // Commit or truncate captured verify-window taps per session to strictly the kept frontier.
        for (std::size_t i = 0; i < keep.size(); ++i) {
            if (auto* obs = members[i]->tap_observer) {
                if (keep[i] == 0) obs->rollback(members[i]->length);
                else obs->commit_through(members[i]->length);
            }
        }
    } catch (...) {
        cudaStreamSynchronize(m.stream);
        m.commit_tail.synced();
        m.mtp_inflight = false;
        for (std::size_t i = done; i < members.size(); ++i) m.poison(*members[i]);
        if (done == members.size())  // the final sync failed: nothing is known to be committed
            for (auto* s : members) m.poison(*s);
        throw;
    }
}

void Prefill::abort_cohort() noexcept {
    auto& m = *impl_;
    cudaStreamSynchronize(m.stream);
    m.commit_tail.synced();
    m.mtp_inflight = false;
    for (auto* s : m.cohort) m.poison(*s);  // conv/PLE histories may have advanced: the session needs a new prefill
    m.cohort.clear();
    m.cohort_open = false;
    m.window = false;
    m.window_has_taps = false;
    m.qsa_cut = nullptr;
}

void Prefill::Impl::replay_taps(const Segment& seg) {
    auto* obs = seg.s->tap_observer;
    if (!obs) return;
    const bool f32_residual = cfg.decode_f32_residual;
    const ::strix::spec::WindowTap scope(tap_pos_dev, seg.p0, true);
    if (obs->tap_block_input()) {
        const void* src = hidden + std::uint64_t{seg.offset} * geometry.model.hidden;
        for (std::uint32_t l = 1U; l < geometry.model.layers; ++l)
            if (obs->taps(l - 1U)) obs->capture(l - 1U, src, seg.p0, seg.rows, sizeof(std::uint16_t), true, true, stream);
    } else {
        const void* src = f32_residual
            ? static_cast<const void*>(wide_a_f32 + std::uint64_t{seg.offset} * geometry.model.expanded())
            : static_cast<const void*>(wide_a + std::uint64_t{seg.offset} * geometry.model.expanded());
        for (std::uint32_t l = 0U; l < geometry.model.layers; ++l)
            if (obs->taps(l)) obs->capture(l, src, seg.p0, seg.rows,
                                           f32_residual ? sizeof(float) : sizeof(std::uint16_t), false, true, stream);
    }
}

void Prefill::Impl::window_prologue(const Segment* seg, std::uint32_t count) {
    ck(cudaMemsetAsync(moe_sticky, 0, (1 + window_stride) * 4, stream), "moe sticky clear");
    if (window_has_taps && tap_pos_dev && tap_pos_pinned)
        ck(cudaMemcpyAsync(tap_pos_dev, tap_pos_pinned, sizeof(std::uint64_t), cudaMemcpyHostToDevice, stream), "tap position upload");
    if (uses_gdn_replay(seg, count))
        ck(cudaMemcpyAsync(gdn_replay, gdn_replay_pinned, sizeof(gdn::ReplayWindow), cudaMemcpyHostToDevice, stream),
            "GDN replay window upload");
    if (table_mode) {
        // the replay's descriptor table (filled on the host before the launch), then the snapshots through it
        ck(cudaMemcpyAsync(seg_table, seg_table_pinned, count * sizeof(SegTable), cudaMemcpyHostToDevice, stream), "descriptor table");
        for (std::uint32_t i = 0; i < count; ++i) {
            copy_slot_kernel<<<64, 256, 0, stream>>>(&seg_table[i].gdn_conv, &seg_table[i].conv_before, geometry.model.gdn_layers() * gdn::kConvStateHalfs / 2);
            copy_slot_kernel<<<8, 256, 0, stream>>>(&seg_table[i].ple_conv, &seg_table[i].ple_before, geometry.model.expanded() * pm::kConvHistory / 2);
        }
        ck(cudaGetLastError(), "snapshot copies");
        return;
    }
    for (std::uint32_t i = 0; i < count; ++i) {
        SessionState& s = *seg[i].s;
        ck(cudaMemcpyAsync(s.conv_before, s.gdn_conv, geometry.model.gdn_layers() * geometry.gdn_conv_layer_bytes(), cudaMemcpyDeviceToDevice, stream), "conv snapshot");
        ck(cudaMemcpyAsync(s.ple_before, s.ple_conv, geometry.ple_conv_bytes(), cudaMemcpyDeviceToDevice, stream), "ple snapshot");
    }
}

void Prefill::Impl::step_tail(std::uint32_t rows, bool want_logits) {
    nvtx_push("head");
    struct Pop { ~Pop() { nvtx_pop(); } } pop;
    hc::HcMixArgs a;
    a.input = final_wide;
    a.norm = static_cast<const float*>(w.get("output_hc_norm.weight"));
    a.inject = nullptr;
    a.packed = hc_out;
    a.rows = rows;
    a.normalized = normalized;
    a.injection = injection;
    a.output = hidden;
    a.workspace_layout = hc::HcWorkspaceLayout::automatic;
    if (final_wide_f32) hc::hc_mix_f32(a, final_wide_f32, nullptr, tables, stream);
    else hc::hc_mix(a, tables, stream);
    const void* head = w.get("output.weight");
    static const bool head1 = strix::envcfg::flag("STRIX_QRTX_HEAD1", false);
    const bool use_screened = !want_logits && !head1 && target_screen && target_screen->usable() &&
                              rows > 0U && rows <= target_screen->max_lanes();
    if (use_screened) {
        namespace hs = strix::cuda::core::head_screened;
        namespace hp = strix::cuda::core::head_argmax;
        const unsigned width = geometry.model.hidden;
        ck(hs::launch_widen_bf16_rows(hidden, rows, width, width, target_screen_x, width, stream), "head widen");
        ck(target_screen->enqueue(target_screen_x, hp::EmitIndexOrNone{argmax_dev}, stream, rows, width),
           "head screened");
    } else {
        if (head1)  // reference seam: the one-row kernel per row
            for (std::uint32_t r = 0; r < rows; ++r)
                hc::lm_head(hidden + std::uint64_t{r} * geometry.model.hidden, head, hc::kVocab, head_logits + std::uint64_t{r} * hc::kVocab, stream);
        else
            for (std::uint32_t r0 = 0; r0 < rows; r0 += 8U)  // the head kernel takes 1..8 rows; same per-row DAG at every count
                hc::lm_head_rows(hidden + std::uint64_t{r0} * geometry.model.hidden, geometry.model.hidden, std::min(8U, rows - r0), head, hc::kVocab,
                                 head_logits + std::uint64_t{r0} * hc::kVocab, hc::kVocab, stream);
        {  // greedy pick per row (select_greedy_token semantics: a non-finite logit -> 0xffffffff), shared multi-block form
            namespace hp = strix::cuda::core::head_argmax;
            hp::View v;
            v.logits = head_logits;
            v.stride = hc::kVocab;
            v.count = hc::kVocab;
            v.rows = rows;
            v.partial = reinterpret_cast<strix::head_argmax::Pick*>(argmax_dev + window_stride);
            ck(hp::pick_rows(v, hp::EmitIndexOrNone{argmax_dev}, stream), "head pick");
        }
    }
    ck(cudaMemcpyAsync(argmax_pinned, argmax_dev, std::uint64_t{rows} * 4, cudaMemcpyDeviceToHost, stream), "argmax d2h");
    if (window) ck(cudaMemcpyAsync(moe_sticky_pinned, moe_sticky, (1 + rows) * 4, cudaMemcpyDeviceToHost, stream), "moe sticky d2h");
}

StepResult Prefill::verify(const std::uint32_t* tokens, std::uint32_t rows, std::uint64_t position, bool want_logits) {
    auto r = verify_cohort({CohortRows{0, tokens, rows, position}}, want_logits);
    if (!r[0].ok) {  // the single-session contract: throw (the window is undone, the session stays usable)
        commit_cohort({0});
        throw std::runtime_error(r[0].error);
    }
    return std::move(r[0]);
}

namespace {
// Highest position a cohort window writes (tiered receipt: context actually filled).
std::uint64_t cohort_high(const std::vector<CohortRows>& cohort) {
    std::uint64_t h = 0;
    for (const auto& c : cohort) h = std::max<std::uint64_t>(h, c.position + c.rows);
    return h;
}
}  // namespace

std::vector<StepResult> Prefill::verify_cohort(const std::vector<CohortRows>& cohort, bool want_logits) {
    auto& m = *impl_;
    // A replay bypasses run_block and its exchange and slot checks.
    if (m.tier_prefill_failure) throw std::runtime_error("prefill: tiered exchange is poisoned; recreate engine");
    if (m.tier) m.tier->require_promotion_health();
    if (cohort.size() > 1U) qwen_route::require_composition(m.route_policy.enabled, qwen_route::Composition::cohort);
    if (m.use_graphs) qwen_route::require_composition(m.route_policy.enabled, qwen_route::Composition::graphs);
    if (!m.cfg.decode) throw std::logic_error("step() needs Config::decode");
    if (m.cohort_open) throw std::logic_error("verify() with an open window: commit() first");
    if (cohort.empty()) throw std::invalid_argument("verify_cohort: empty cohort");
    std::uint32_t total = 0;
    std::vector<SessionState*> members;
    for (const auto& c : cohort) {
        auto& s = m.session(c.session);
        if (std::find(members.begin(), members.end(), &s) != members.end()) throw std::invalid_argument("verify_cohort: session twice");
        if (s.window_open) throw std::logic_error("verify() with an open window: commit() first");
        if (s.prefilling) throw std::logic_error("verify(): session " + std::to_string(s.id) + " has a prefill chunk in flight");
        if (s.length == 0) throw std::logic_error("verify(): session " + std::to_string(s.id) + " has no prefilled state");
        if (c.position != s.length)
            throw std::invalid_argument("verify(): position " + std::to_string(c.position) + " != session length " + std::to_string(s.length));
        if (c.rows == 0 || c.rows > cohort_plan::kMaxWindowRows) throw std::invalid_argument("step rows out of range");
        if (c.position + c.rows > s.capacity) throw std::invalid_argument("step beyond the session's capacity");
        if (cohort.size() > 1U && s.image && c.position < s.image->boundary())
            throw std::invalid_argument("verify_cohort: session " + std::to_string(s.id) +
                                        " is below its image prompt's boundary (its windows run alone)");
        if (!s.gdn_base || (s.gdn_state != s.gdn_base && s.gdn_other != s.gdn_base))
            throw std::logic_error("decode graphs: GDN buffer parity lost");
        members.push_back(&s);
        total += c.rows;
    }
    if (cohort.size() > cohort_plan::session_cap(window_capacity()))
        throw std::invalid_argument("verify_cohort: too many sessions for the window workspace");
    if (total > window_capacity()) throw std::invalid_argument("step rows out of range");
    const std::uint32_t pad = total <= 8U ? total : round_up(total, 16U);
    if (pad > m.cap) throw std::invalid_argument("step rows out of range");
    if (total < pad) {  // receipt: what run_block's routed MoE does with this window's padding rows
        if (moe_rows_policy(m.cfg.moe_real_rows, m.tier != nullptr).effective) {
            ++m.moe_real_row_windows;
            m.moe_padding_rows_skipped += pad - total;
        } else {
            ++m.moe_padded_windows;
        }
    }
    // The pinned window inputs (ids_pinned, ple_ids_host, seg_table_pinned, gdn_replay_pinned, qsa_maps_pinned) are
    // rewritten below and read by the copies of this window only when it executes: every earlier window synchronized the
    // decode stream before returning, and commit_one/undo_one never read any of those pinned buffers on the device.
    // With STRIX_QRTX_COMMIT_ASYNC=1 (non-tiered, no mtp_inflight), host prep overlaps the pending commit tail and
    // verify launches directly behind it on m.stream (one-time graph capture below still drains first).
    const auto ready = cudaStreamQuery(m.stream);
    if (ready != cudaSuccess && ready != cudaErrorNotReady) ck(ready, "verify stream");
    if (ready == cudaSuccess) {
        m.commit_tail.synced();
        m.mtp_inflight = false;
    } else if (m.mtp_inflight || (m.commit_tail.verify_needs_sync() && m.tier)) {
        ck(cudaStreamSynchronize(m.stream), "verify tails");
        m.commit_tail.synced();
        m.mtp_inflight = false;
    } else if (!m.commit_tail.verify_overlap_ok(false, m.mtp_inflight || m.tier != nullptr)) {
        throw std::logic_error("verify_cohort(): the decode stream is still busy (pinned window inputs would race)");
    }
    std::vector<Segment> segs;
    Impl::GraphKey key;
    bool has_taps = false;
    for (const auto* s : members) has_taps = has_taps || s->tap_observer != nullptr;
    // Tapped sessions capture pointers to their own PostMixState plane; keep their graphs session-keyed (never shared
    // across sessions via table_mode) so drop_session_graphs() drops them on observer change.
    const bool table = m.use_graphs && m.graph_table && !has_taps;
    const bool multi_key = m.multiseg && cohort.size() > 1;  // single-session windows launch the same in both modes
    if (table) key.push_back(multi_key ? kTableKey - 1U : kTableKey);
    std::uint32_t off = 0;
    for (std::size_t i = 0; i < cohort.size(); ++i) {
        const auto& c = cohort[i];
        auto& s = *members[i];
        std::memcpy(m.ids_pinned + off, c.tokens, std::uint64_t{c.rows} * 4);
        s.ngram_before[0] = s.ngram[0];
        s.ngram_before[1] = s.ngram[1];
        s.window_tokens.assign(c.tokens, c.tokens + c.rows);
        s.window_rows = c.rows;
        s.window_position = c.position;
        s.window_offset = off;
        segs.push_back(Segment{&s, m.ids_pinned + off, c.position, c.rows, off});
        if (table) key.push_back(c.rows);
        else {
            key.push_back(s.id);
            key.push_back(c.rows * 2U + (s.gdn_state == s.gdn_base ? 0U : 1U));
        }
        off += c.rows;
    }
    const bool full_head = want_logits && m.target_screen != nullptr;
    if (table) { if (full_head) key.push_back(kLogitsKey); }
    else { key.push_back(kModeKey); key.push_back((multi_key ? 1U : 0U) | (full_head ? 2U : 0U) | (has_taps ? 4U : 0U)); }
    const auto n = static_cast<std::uint32_t>(segs.size());
    // registered before the first launch: any failure below poisons exactly these sessions (n-gram restored, length 0)
    for (auto* s : members) s->window_open = true;
    m.cohort = members;
    m.cohort_open = true;
    std::vector<float> logits;
    m.window = true;
    m.window_has_taps = has_taps && n == 1U;
    try {
        if (m.uses_gdn_replay(segs.data(), n)) {
            const auto& s = *segs[0].s;
            *m.gdn_replay_pinned = gdn::stage_replay_window(s.window_tokens,
                static_cast<std::uint32_t>(s.window_position), static_cast<std::uint32_t>(s.capacity),
                s.conv_before, s.gdn_state, s.gdn_conv, s.gdn_other);
        }
        // a window with rows under an image prompt's overrides runs eager (its rows read the gathered table / spliced rows)
        // Descriptor tables and replay maps only cover native segmented windows.
        // Multi-session tapped windows run eager; single-session tapped windows capture dynamic-position LiveTap nodes.
        const bool graphs = n <= kMaxStepRows && m.use_graphs && !m.image_window(segs.data(), n) &&
                            !(has_taps && (n > 1U || !m.tap_pos_dev || !m.tap_pos_pinned));
        auto it = graphs ? m.graphs.find(key) : m.graphs.end();
        std::uint32_t* seen = nullptr;
        if (graphs && it == m.graphs.end()) {
            if (m.warmed.size() > 16 * m.graph_cap && !m.warmed.count(key)) m.warmed.clear();
            seen = &m.warmed[key];
        }
        if (!graphs || (it == m.graphs.end() && *seen == 0)) {
            // eager (also the warm-up before the first capture of this key)
            if (m.window_has_taps && m.tap_pos_pinned) *m.tap_pos_pinned = segs[0].p0;
            m.window_prologue(segs.data(), n);
            m.run_block(segs.data(), n, pad);
            m.step_tail(total, want_logits);
            if (seen) *seen += 1;
            ++m.eager_windows;
        } else {
            bool captured_this_call = false;
            if (it == m.graphs.end()) {
                // capture: the same launches as the eager path, cut at every QSA core; host-side PLE hashing during the
                // capture is undone (the replay hashes the window itself)
                while (m.graphs.size() >= m.graph_cap) {
                    auto lru = m.graphs.begin();
                    for (auto g = m.graphs.begin(); g != m.graphs.end(); ++g) if (g->second.used < lru->second.used) lru = g;
                    m.drop_graph(lru);
                }
                Impl::StepGraph g;
                qsa::MultiShape dev_shape{};
                std::uint32_t seg_rows[kMaxStepRows] = {};
                bool own_pools = true;  // every session keeps its pooled keys (else each window re-pools from block 0)
                for (std::uint32_t i = 0; i < n; ++i) { seg_rows[i] = segs[i].rows; own_pools = own_pools && segs[i].s->pooled[0]; }
                const bool dev_qsa = m.qsa_graph && own_pools && (m.multiseg || n == 1) && qsa::graph_shape(seg_rows, n, m.qws, dev_shape, m.cfg.qsa_kv_fp16);
                const auto close = [&] {
                    cudaGraph_t graph = nullptr;
                    ck(cudaStreamEndCapture(m.stream, &graph), "end capture");
                    cudaGraphExec_t exec = nullptr;
                    const auto st = ::strix::device::native::instantiate_segment_graph(&exec, graph, 0);
                    cudaGraphDestroy(graph);
                    ck(st, "graph instantiate");
                    g.seg.push_back(exec);
                };
                if (m.commit_tail.verify_needs_sync()) {
                    ck(cudaStreamSynchronize(m.stream), "verify capture commit tail");
                    m.commit_tail.synced();
                }
                if (m.window_has_taps) *m.tap_pos_pinned = segs[0].p0;
                ck(cudaStreamBeginCapture(m.stream, cudaStreamCaptureModeRelaxed), "begin capture");
                if (dev_qsa) {  // one graph: the QSA cores read the maps the replay copies first
                    ck(cudaMemcpyAsync(m.qsa_maps, m.qsa_maps_pinned, impl_->geometry.model.qsa_layers() * sizeof(qsa::ReplaySegmentMap), cudaMemcpyHostToDevice, m.stream),
                       "qsa maps");
                    m.qsa_dev_shape = &dev_shape;
                } else {
                    m.qsa_cut = [&](std::uint32_t) {
                        close();
                        ck(cudaStreamBeginCapture(m.stream, cudaStreamCaptureModeRelaxed), "begin capture");
                    };
                }
                try {
                    m.table_mode = table;
                    m.window_prologue(segs.data(), n);
                    if (m.window_has_taps) {
                        const ::strix::spec::WindowTap tap_scope(m.tap_pos_dev, segs[0].p0, false);
                        m.run_block(segs.data(), n, pad);
                    } else {
                        m.run_block(segs.data(), n, pad);
                    }
                    m.step_tail(total, want_logits);
                    m.table_mode = false;
                    close();
                } catch (...) {
                    m.table_mode = false;
                    m.qsa_cut = nullptr;
                    m.qsa_dev_shape = nullptr;
                    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(m.stream, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
                        cudaGraph_t graph = nullptr;
                        cudaStreamEndCapture(m.stream, &graph);
                        if (graph) cudaGraphDestroy(graph);
                    }
                    for (auto exec : g.seg) cudaGraphExecDestroy(exec);
                    throw;
                }
                m.qsa_cut = nullptr;
                m.qsa_dev_shape = nullptr;
                for (auto* s : members) { s->ngram[0] = s->ngram_before[0]; s->ngram[1] = s->ngram_before[1]; }
                m.warmed.erase(key);
                ++m.graph_captures;
                it = m.graphs.emplace(key, std::move(g)).first;
                captured_this_call = true;
            }
            it->second.used = ++m.graph_clock;
            if (table)  // this window's sessions and buffer parity (the replay copies it to the device first)
                for (std::uint32_t i = 0; i < n; ++i) {
                    const auto& ss = *segs[i].s;
                    m.seg_table_pinned[i] = SegTable{ss.gdn_state, ss.gdn_other, ss.gdn_conv, ss.ple_conv, ss.conv_before, ss.ple_before};
                }
            if (m.window_has_taps) {
                *m.tap_pos_pinned = segs[0].p0;
                if (!captured_this_call) m.replay_taps(segs[0]);
            }
            for (const auto& sg : segs)
                pm::ple_history_hash_rows(m.ple_contract, sg.tokens, sg.rows, sg.p0, sg.s->ngram,
                                  m.ple_ids_host + std::uint64_t{sg.offset} * pm::kPleHeads);
            const auto& seg = it->second.seg;
            if (seg.size() == 1) {  // QSA in the graph: this window's maps, then one launch
                m.qsa_replay_maps(segs.data(), n);
                ck(cudaGraphLaunch(seg[0], m.stream), "graph launch");
            } else {
                ck(cudaGraphLaunch(seg[0], m.stream), "graph launch");
                for (std::uint32_t o = 0; o < impl_->geometry.model.qsa_layers(); ++o) {
                    m.qsa_layer(impl_->geometry.model.full_interval * o + impl_->geometry.model.full_interval - 1U, segs.data(), n);
                    ck(cudaGraphLaunch(seg[o + 1], m.stream), "graph launch");
                }
            }
            ++m.graph_replays;
        }
        m.window = false;
        m.window_has_taps = false;
        if (want_logits) {
            logits.resize(std::uint64_t{total} * hc::kVocab);
            ck(cudaMemcpyAsync(logits.data(), m.head_logits, logits.size() * 4, cudaMemcpyDeviceToHost, m.stream), "logits d2h");
        }
        if (m.tier) m.tier_step_end(cohort_high(cohort));
        else ck(cudaStreamSynchronize(m.stream), "step");
        m.commit_tail.synced();
        m.mtp_inflight = false;
    } catch (...) {
        m.window = false;
        m.window_has_taps = false;
        m.qsa_cut = nullptr;
        cudaStreamSynchronize(m.stream);
        m.commit_tail.synced();
        m.mtp_inflight = false;
        for (auto* s : members) m.poison(*s);
        m.cohort.clear();
        m.cohort_open = false;
        throw;
    }
    // Per-entry outcome. A routed-MoE failure word (any layer) makes the MoE skip every row of that layer: every entry
    // of the window is then suspect. A non-finite row fails only its own entry. Failed entries are committed with keep 0
    // (undo) or dropped by the caller; the others are unaffected.
    const std::uint32_t moe_failure = m.moe_sticky_pinned[0];
    std::vector<StepResult> out(cohort.size());
    for (std::size_t i = 0; i < cohort.size(); ++i) {
        const auto o = segs[i].offset, rows = segs[i].rows;
        auto& r = out[i];
        r.argmax.assign(m.argmax_pinned + o, m.argmax_pinned + o + rows);
        if (want_logits)
            r.logits.assign(logits.begin() + static_cast<std::ptrdiff_t>(std::uint64_t{o} * hc::kVocab),
                            logits.begin() + static_cast<std::ptrdiff_t>(std::uint64_t{o + rows} * hc::kVocab));
        for (std::uint32_t k = 0; k < rows; ++k) r.moe_status |= m.moe_sticky_pinned[1 + o + k];
        if (moe_failure) {
            r.ok = false;
            r.error = "decode step: routed MoE failure in the window (summary bits " + std::to_string(moe_failure) +
                      ", this entry's row bits " + std::to_string(r.moe_status) + ")";
        }
        for (std::uint32_t k = 0; k < rows && r.ok; ++k) {
            if (r.argmax[k] == 0xffffffffU) { r.ok = false; r.error = "decode step: non-finite logits"; }
            else if (want_logits && r.argmax[k] != hc::first_max_token(r.logits.data() + std::uint64_t{k} * hc::kVocab, hc::kVocab)) {
                r.ok = false;
                r.error = "decode step: device argmax differs from the host selection";
            }
        }
    }
    if (moe_failure) {
        std::string rows_bits;
        for (std::uint32_t k = 0; k < total; ++k) rows_bits += (k ? "," : "") + std::to_string(m.moe_sticky_pinned[1 + k]);
        std::fprintf(stderr, "qwen-rtx: routed MoE failure in a %zu-session window (summary %u, row bits [%s])\n", cohort.size(),
                     moe_failure, rows_bits.c_str());
    }
    return out;
}

SessionId Prefill::create_session() {
    auto& m = *impl_;
    qwen_route::require_composition(m.route_policy.enabled, qwen_route::Composition::cohort);
    if (!m.cfg.decode) throw std::logic_error("create_session() needs Config::decode");
    return m.new_session(m.cfg.session_positions ? m.cfg.session_positions : m.cfg.max_positions).id;
}

SessionId Prefill::create_session(std::uint64_t positions) {
    auto& m = *impl_;
    qwen_route::require_composition(m.route_policy.enabled, qwen_route::Composition::cohort);
    if (!m.cfg.decode) throw std::logic_error("create_session() needs Config::decode");
    return m.new_session(positions).id;
}

// New position buffers of `positions` for an idle session (session 0 too); its state is discarded (length 0) and the
// graphs that captured its old pointers are dropped. Fixed buffers (GDN/conv state) stay.
void Prefill::reserve_session(SessionId session, std::uint64_t positions) {
    auto& m = *impl_;
    auto& s = m.session(session);
    if (s.window_open || s.prefilling || m.cohort_open) throw std::logic_error("reserve_session() with an open window or a chunk in flight");
    if (positions == 0 || positions > m.cfg.max_positions) throw std::invalid_argument("reserve_session(): positions 1..max_positions");
    m.mtp_on(qmd::Use::replace_rows, s);  // the state is discarded
    m.tap_begin_sequence(s, 0);
    if (positions == s.capacity) { s.length = 0; return; }
    ck(cudaStreamSynchronize(m.stream), "session resize");
    m.commit_tail.synced();
    m.mtp_inflight = false;
    m.drop_session_graphs(session);
    for (void* p : s.row_allocations) cudaFree(p);
    s.row_allocations.clear();
    s.bytes -= m.rows_bytes_at(s.capacity);
    s.capacity = 0;
    s.length = 0;
    std::fill(std::begin(s.pooled_valid), std::end(s.pooled_valid), 0U);
    s.mtp_pooled_valid = 0;
    m.alloc_rows(s, positions);  // throws with no row buffer left: the caller re-sizes again or destroys
}

std::uint64_t Prefill::capacity(SessionId session) const { return impl_->session(session).capacity; }

std::uint64_t Prefill::session_bytes(SessionId session) const { return impl_->session(session).bytes; }

std::uint64_t Prefill::session_bytes_at(std::uint64_t positions) const {
    return impl_->fixed_session_bytes() + impl_->rows_bytes_at(positions);
}

void Prefill::destroy_session(SessionId session) {
    auto& m = *impl_;
    if (session == 0) throw std::invalid_argument("session 0 belongs to the engine");
    auto& s = m.session(session);
    if (s.window_open || s.prefilling) throw std::logic_error("destroy_session() with an open window or a chunk in flight");
    m.mtp_on(qmd::Use::replace_rows, s);  // never launched into freed rows
    ck(cudaStreamSynchronize(m.stream), "session drop");
    m.commit_tail.synced();
    m.mtp_inflight = false;
    m.drop_session_graphs(session);
    for (void* p : s.row_allocations) cudaFree(p);
    for (void* p : s.allocations) cudaFree(p);
    m.sessions.erase(session);
}

std::uint64_t Prefill::session_bytes() const { return impl_->session(0).bytes; }

std::uint64_t Prefill::length(SessionId session) const { return impl_->session(session).length; }

std::uint64_t Prefill::row_bytes() const { return (impl_->geometry.model.qsa_layers() + (impl_->mtp ? 1ULL : 0ULL)) * (impl_->geometry.kv_row_bytes() + impl_->geometry.index_row_bytes()); }

std::uint64_t Prefill::fixed_bytes() const {
    return impl_->state_bytes(impl_->geometry.model.gdn_layers()) + impl_->geometry.model.gdn_layers() * impl_->geometry.gdn_conv_layer_bytes() + impl_->geometry.ple_conv_bytes() + 8;
}

void Prefill::Impl::copy_rows(SessionState& s, std::uint64_t first, std::uint64_t count, void* data, bool importing, bool target_only) {
    auto* cursor = static_cast<std::uint8_t*>(data);
    const auto copy = [&](std::uint16_t* dev, std::uint64_t width) {
        const auto bytes = count * width;
        auto* row = reinterpret_cast<std::uint8_t*>(dev) + first * width;
        ck(cudaMemcpyAsync(importing ? row : cursor, importing ? cursor : row, bytes,
                           cudaMemcpyDefault, state_copy.stream), "prefix rows");
        cursor += bytes;
    };
    for (auto* kv : s.kv) copy(kv, geometry.kv_row_bytes());
    for (auto* index : s.raw_index) copy(index, geometry.index_row_bytes());
    if (mtp && !target_only) { copy(s.mtp_kv, geometry.kv_row_bytes()); copy(s.mtp_index, geometry.index_row_bytes()); }
}

void Prefill::Impl::copy_fixed(SessionState& s, void* data, bool importing) {
    auto* cursor = static_cast<std::uint8_t*>(data);
    const auto copy = [&](void* state, std::uint64_t bytes) {
        ck(cudaMemcpyAsync(importing ? state : cursor, importing ? cursor : state, bytes,
                           cudaMemcpyDefault, state_copy.stream), "prefix fixed");
        cursor += bytes;
    };
    // Preserve the current-buffer parity: pointer graphs key it and table graphs read it at replay.
    copy(s.gdn_state, state_bytes(geometry.model.gdn_layers()));
    copy(s.gdn_conv, geometry.model.gdn_layers() * geometry.gdn_conv_layer_bytes());
    copy(s.ple_conv, geometry.ple_conv_bytes());
    copy(s.ngram, sizeof(s.ngram));
}

void Prefill::export_rows(SessionId session, std::uint64_t first, std::uint64_t count, void* dst) {
    export_segments(session, {{first, count, dst}}, nullptr);
}

void Prefill::export_fixed(SessionId session, void* dst) {
    if (!dst) throw std::invalid_argument("prefix export fixed pointer");
    export_segments(session, {}, dst);
}

void Prefill::export_segments(SessionId session, const std::vector<RowSegment>& segments, void* fixed_dst) {
    auto& m = *impl_;
    auto& s = m.session(session);
    qwen_route::require_composition(m.route_policy.enabled, qwen_route::Composition::prefix_cache);
    for (const auto& seg : segments)
        if (!seg.data || seg.first > s.length || seg.count > s.length - seg.first)
            throw std::invalid_argument("prefix export rows range");
    const auto stream = m.state_copy_stream(s);
    try {
        for (const auto& seg : segments) m.copy_rows(s, seg.first, seg.count, const_cast<void*>(seg.data), false);
        if (fixed_dst) m.copy_fixed(s, fixed_dst, false);
        ck(cudaStreamSynchronize(stream), "prefix export segments");
    }
    catch (...) { cudaStreamSynchronize(stream); throw; }
}

void Prefill::import_state(SessionId session, std::uint64_t length, const std::vector<RowSegment>& segments, const void* fixed,
                           std::uint64_t source_target) {
    auto& m = *impl_;
    auto& s = m.session(session);
    qwen_route::require_composition(m.route_policy.enabled, qwen_route::Composition::untagged_state_import);
    if ((source_target != 0 || m.cfg.qsa_kv_fp16) && source_target != s.target_identity)
        throw std::invalid_argument("prefix import target identity mismatch");
    if (!fixed || length == 0 || length >= s.capacity) throw std::invalid_argument("prefix import length/fixed");
    m.mtp_on(qmd::Use::replace_rows, s);  // the import replaces the rows
    std::uint64_t end = 0;
    for (const auto& seg : segments) {
        if (!seg.data || seg.first != end || seg.count == 0 || seg.count > length - end)
            throw std::invalid_argument("prefix import segments must cover [0,length)");
        end += seg.count;
    }
    if (end != length) throw std::invalid_argument("prefix import incomplete rows");
    const auto stream = m.state_copy_stream(s);
    s.length = 0;  // a failed transfer must never expose a partially restored session
    try {
        for (const auto& seg : segments) m.copy_rows(s, seg.first, seg.count, const_cast<void*>(seg.data), true);
        m.copy_fixed(s, const_cast<void*>(fixed), true);
        ck(cudaStreamSynchronize(stream), "prefix import");
    } catch (...) { cudaStreamSynchronize(stream); throw; }
    for (auto& valid : s.pooled_valid) valid = 0;
    s.mtp_pooled_valid = 0;
    s.length = length;
    if (s.tap_observer) {
        m.tap_begin_sequence(s, 0);
        s.tap_observer->commit_through(s.length);
    }
}

CanonicalState Prefill::capture_canonical(SessionId session) {
    auto& m = *impl_;
    if (const auto refusal = recurrent_state_route_refusal(m.state_type, false, "canonical snapshot (untagged f32 matrix)"); !refusal.empty())
        throw std::invalid_argument(refusal);
    auto& s = m.session(session);
    if (m.mtp && !m.cfg.diagnostic_bf16_mtp) throw std::invalid_argument("canonical snapshot MTP-sidecar layout is unqualified");
    if (!s.length || s.length >= s.capacity) throw std::invalid_argument("canonical snapshot length");
    CanonicalState out;
    out.target = numerical_identity().hash;
    out.engine_binding = m.snapshot_binding;
    out.length = s.length;
    const auto canonical_width = m.cfg.diagnostic_bf16_mtp ? impl_->geometry.model.qsa_layers() * (impl_->geometry.kv_row_bytes() + impl_->geometry.index_row_bytes()) : row_bytes();
    const auto bytes = qwen_route::checked_extent(s.length, canonical_width, canonical_width);
    if (bytes > std::numeric_limits<std::size_t>::max()) throw std::overflow_error("canonical snapshot size");
    out.rows.resize(static_cast<std::size_t>(bytes));
    out.fixed.resize(static_cast<std::size_t>(fixed_bytes()));
    if (s.held) out.held.resize(impl_->geometry.model.expanded() * 2U);
    const auto stream = m.state_copy_stream(s); // also rejects an open window/chunk
    try {
        m.copy_rows(s, 0, s.length, out.rows.data(), false, m.cfg.diagnostic_bf16_mtp);
        if (m.cfg.diagnostic_bf16_mtp) {
            out.mtp_binding = {out.target,m.snapshot_binding,s.diagnostic_generation,m.cfg.max_positions,
                qwen_route::hash_part(qwen_route::hash_part(0xcbf29ce484222325ULL,m.cfg.mtp_sidecar_gguf),m.cfg.draft_vocab),1};
            const auto live = s.length - 1;
            out.mtp_rows.resize(static_cast<std::size_t>(live * (impl_->geometry.kv_row_bytes() + impl_->geometry.index_row_bytes())));
            if (live) {
                ck(cudaMemcpyAsync(out.mtp_rows.data(),s.mtp_kv,live*impl_->geometry.kv_row_bytes(),cudaMemcpyDeviceToHost,stream),"canonical mtp kv");
                ck(cudaMemcpyAsync(out.mtp_rows.data()+live*impl_->geometry.kv_row_bytes(),s.mtp_index,live*impl_->geometry.index_row_bytes(),cudaMemcpyDeviceToHost,stream),"canonical mtp index");
            }
            for (unsigned i=0;i<impl_->geometry.model.qsa_layers()+1U;++i) {
                const auto valid=i<impl_->geometry.model.qsa_layers()?s.pooled_valid[i]:s.mtp_pooled_valid;
                const auto bound=i<impl_->geometry.model.qsa_layers()?s.length/qsa::kRatio:live/qsa::kRatio;
                if (valid>bound) throw std::logic_error("canonical dirty pooled prefix extent");
                out.pool_valid.push_back(valid);
                out.pools.emplace_back(static_cast<std::size_t>(valid)*qsa::kIndexDim);
                if (valid) ck(cudaMemcpyAsync(out.pools.back().data(),i<impl_->geometry.model.qsa_layers()?s.pooled[i]:s.mtp_pooled,
                    std::uint64_t{valid}*qsa::kIndexDim*4,cudaMemcpyDeviceToHost,stream),"canonical retained pool");
            }
        }
        m.copy_fixed(s, out.fixed.data(), false);
        if (s.held) ck(cudaMemcpyAsync(out.held.data(), s.held, out.held.size(),
                                      cudaMemcpyDeviceToHost, stream), "canonical held export");
        ck(cudaStreamSynchronize(stream), "canonical export");
    } catch (...) { cudaStreamSynchronize(stream); throw; }
    return out;
}

void Prefill::restore_canonical(const CanonicalState& state, SessionId session) {
    auto& m = *impl_;
    if (const auto refusal = recurrent_state_route_refusal(m.state_type, false, "canonical snapshot (untagged f32 matrix)"); !refusal.empty())
        throw std::invalid_argument(refusal);
    auto& s = m.session(session);
    m.mtp_on(qmd::Use::replace_rows, s);  // the snapshot replaces the rows
    if (m.mtp && !m.cfg.diagnostic_bf16_mtp) throw std::invalid_argument("canonical snapshot MTP-sidecar layout is unqualified");
    if (!state.length || state.length >= s.capacity) throw std::invalid_argument("canonical snapshot length");
    if (m.cfg.diagnostic_bf16_mtp) {
        const qwen_mtp_diagnostic::Binding expected{numerical_identity().hash,m.snapshot_binding,s.diagnostic_generation,m.cfg.max_positions,
            qwen_route::hash_part(qwen_route::hash_part(0xcbf29ce484222325ULL,m.cfg.mtp_sidecar_gguf),m.cfg.draft_vocab),1};
        qwen_mtp_diagnostic::binding(state.mtp_binding,expected);
        if (!state.length || state.mtp_rows.size()!=(state.length-1)*(impl_->geometry.kv_row_bytes() + impl_->geometry.index_row_bytes()) || state.pools.size()!=impl_->geometry.model.qsa_layers()+1U || state.pool_valid.size()!=impl_->geometry.model.qsa_layers()+1U)
            throw std::invalid_argument("canonical MTP extent");
        for (unsigned i=0;i<impl_->geometry.model.qsa_layers()+1U;++i)
            if (state.pool_valid[i]>(i<impl_->geometry.model.qsa_layers()?state.length:state.length-1)/qsa::kRatio || state.pools[i].size()!=std::uint64_t{state.pool_valid[i]}*qsa::kIndexDim)
                throw std::invalid_argument("canonical pooled extent");
    }
    const auto canonical_width = m.cfg.diagnostic_bf16_mtp ? impl_->geometry.model.qsa_layers() * (impl_->geometry.kv_row_bytes() + impl_->geometry.index_row_bytes()) : row_bytes();
    qwen_route::validate_snapshot(state.target, numerical_identity().hash,
        state.engine_binding, m.snapshot_binding,
        state.length, s.capacity, state.rows.size(), canonical_width,
        state.fixed.size(), fixed_bytes(), state.held.size(), s.held ? impl_->geometry.model.expanded() * 2U : 0U);
    const auto stream = m.state_copy_stream(s);
    s.length = 0;
    try {
        m.copy_rows(s, 0, state.length, const_cast<std::uint8_t*>(state.rows.data()), true, m.cfg.diagnostic_bf16_mtp);
        if (m.cfg.diagnostic_bf16_mtp) {
            const auto live=state.length-1;
            if (live) {
                ck(cudaMemcpyAsync(s.mtp_kv,state.mtp_rows.data(),live*impl_->geometry.kv_row_bytes(),cudaMemcpyHostToDevice,stream),"restore mtp kv");
                ck(cudaMemcpyAsync(s.mtp_index,state.mtp_rows.data()+live*impl_->geometry.kv_row_bytes(),live*impl_->geometry.index_row_bytes(),cudaMemcpyHostToDevice,stream),"restore mtp index");
            }
            // Retain and replay the observed prefix; no recomputation can hide corruption.
            for (unsigned i=0;i<impl_->geometry.model.qsa_layers()+1U;++i) if (state.pool_valid[i])
                ck(cudaMemcpyAsync(i<impl_->geometry.model.qsa_layers()?s.pooled[i]:s.mtp_pooled,state.pools[i].data(),
                    std::uint64_t{state.pool_valid[i]}*qsa::kIndexDim*4,cudaMemcpyHostToDevice,stream),"restore retained pool");
        }
        m.copy_fixed(s, const_cast<std::uint8_t*>(state.fixed.data()), true);
        if (s.held) ck(cudaMemcpyAsync(s.held, state.held.data(), state.held.size(),
                                      cudaMemcpyHostToDevice, stream), "canonical held import");
        ck(cudaStreamSynchronize(stream), "canonical import");
    } catch (...) { cudaStreamSynchronize(stream); throw; }
    for (auto& valid : s.pooled_valid) valid = 0;
    s.mtp_pooled_valid = 0;
    if (m.cfg.diagnostic_bf16_mtp) {
        for (unsigned i=0;i<impl_->geometry.model.qsa_layers();++i) s.pooled_valid[i]=state.pool_valid[i];
        s.mtp_pooled_valid=state.pool_valid[impl_->geometry.model.qsa_layers()];
    }
    s.length = state.length;
    if (s.tap_observer) {
        m.tap_begin_sequence(s, 0);
        s.tap_observer->commit_through(s.length);
    }
}

void Prefill::set_graphs(bool on) {
    if (on) qwen_route::require_composition(impl_->route_policy.enabled, qwen_route::Composition::graphs);
    impl_->use_graphs = on;
}

void Prefill::set_multiseg(bool on) {
    if (on) qwen_route::require_composition(impl_->route_policy.enabled, qwen_route::Composition::multisegment);
    if (impl_->cohort_open) throw std::logic_error("set_multiseg() with an open window");
    impl_->multiseg = on;
}

void Prefill::set_graph_table(bool on) {
    if (on) qwen_route::require_composition(impl_->route_policy.enabled, qwen_route::Composition::graphs);
    if (impl_->cohort_open) throw std::logic_error("set_graph_table() with an open window");
    impl_->graph_table = on;
}

void Prefill::set_graph_cap(std::size_t cap) {
    auto& m = *impl_;
    if (m.cohort_open) throw std::logic_error("set_graph_cap() with an open window");
    m.graph_cap = std::max<std::size_t>(cap, 1);
    while (m.graphs.size() > m.graph_cap) {
        auto lru = m.graphs.begin();
        for (auto g = m.graphs.begin(); g != m.graphs.end(); ++g) if (g->second.used < lru->second.used) lru = g;
        m.drop_graph(lru);
    }
}

GraphCounters Prefill::graph_counters() const {
    const auto& m = *impl_;
    return GraphCounters{m.graphs.size(), m.graph_cap, m.graph_captures, m.graph_replays, m.graph_evictions, m.eager_windows};
}

bool Prefill::has_mtp() const { return !impl_->cfg.mtp_sidecar_gguf.empty(); }
std::uint32_t Prefill::window_capacity() const { return std::min(impl_->cap, impl_->window_stride); }
std::uint32_t Prefill::max_positions() const { return impl_->cfg.max_positions; }

std::string Prefill::draft_stats() const {
    const auto& m = *impl_;
    const auto& t = m.draft_split.tally();
    std::string s = "{\"chains\":" + std::to_string(t.chains) + ",\"launched\":" + std::to_string(t.launched) + ",\"kept\":" +
        std::to_string(t.kept) + ",\"second\":" + std::to_string(t.turns) + ",\"split\":" + std::to_string(m.draft_split_runs) +
        ",\"ms\":" + std::to_string(static_cast<double>(m.draft_ns) * 1e-6) + ",\"captures\":" + std::to_string(m.draft_captures) +
        ",\"replays\":" + std::to_string(m.draft_replays) + ",\"hist\":[";
    for (std::uint32_t n = 0; n < strix::mtp::DraftSplit::kBins; ++n) s += (n ? "," : "") + std::to_string(m.draft_split.kept(n));
    return s + "]}";
}

std::string Prefill::graph_stats() const {
    const auto& m = *impl_;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "{\"graphs\":%s,\"table\":%s,\"cached\":%zu,\"cap\":%zu,\"captures\":%llu,\"replays\":%llu,\"evictions\":%llu,"
                  "\"eager_windows\":%llu}", m.use_graphs ? "true" : "false", m.graph_table ? "true" : "false", m.graphs.size(), m.graph_cap,
                  static_cast<unsigned long long>(m.graph_captures), static_cast<unsigned long long>(m.graph_replays),
                  static_cast<unsigned long long>(m.graph_evictions), static_cast<unsigned long long>(m.eager_windows));
    return buf;
}

// Enqueues one prefill block of session S on the current BlockFields set (its stream and buffers); no host sync.
// Host inputs go through this set's pinned staging (no pageable copy, so the enqueue never waits for the stream).
// Returns the rows of the block.
std::uint32_t Prefill::Impl::prefill_enqueue(SessionState& S, const std::vector<std::uint32_t>& tokens, std::uint64_t position,
                                             std::uint64_t from, std::uint32_t max_rows, bool defer_mtp) {
    if (from == 0) prefill_reset(S, position);
    const auto rows = static_cast<std::uint32_t>(
        std::min<std::uint64_t>({std::uint64_t{std::max<std::uint32_t>(max_rows, 1U)}, position - from, std::uint64_t{cap}}));
    const std::uint64_t p0 = from;
    std::memcpy(tok_pinned, tokens.data() + p0, std::uint64_t{rows} * 4);
    const Segment seg{&S, tok_pinned, p0, rows, 0};
    run_block(&seg, 1, std::max<std::uint32_t>(16U, round_up(rows, 8U)));
    prefill_draft(seg, tokens, position, defer_mtp);
    return rows;
}

void Prefill::Impl::prefill_reset(SessionState& S, std::uint64_t position) {
    for (std::uint32_t o = 0; o < geometry.model.qsa_layers(); ++o) {
        ck(cudaMemsetAsync(S.kv[o], 0, position * geometry.kv_row_bytes(), stream), "kv clear");
        ck(cudaMemsetAsync(S.raw_index[o], 0, position * geometry.index_row_bytes(), stream), "index clear");
    }
    ck(cudaMemsetAsync(S.gdn_state, 0, state_bytes(geometry.model.gdn_layers()), stream), "gdn clear");
    for (auto& v : S.pooled_valid) v = 0;
    S.mtp_pooled_valid = 0;
    ck(cudaMemsetAsync(S.gdn_conv, 0, geometry.model.gdn_layers() * geometry.gdn_conv_layer_bytes(), stream), "conv clear");
    ck(cudaMemsetAsync(S.ple_conv, 0, geometry.ple_conv_bytes(), stream), "ple conv clear");
    S.ngram[0] = S.ngram[1] = 0;
    S.length = 0;
    tap_begin_sequence(S, position);
}

void Prefill::Impl::prefill_draft(const Segment& seg, std::span<const std::uint32_t> tokens, std::uint64_t position,
                                  bool defer_mtp) {
    auto& S = *seg.s;
    const auto p0 = seg.p0;
    const auto rows = seg.rows;
    if (S.held && p0 + rows == position)
        ck(cudaMemcpyAsync(S.held, block_tap() + std::uint64_t{seg.offset + rows - 1U} * geometry.model.expanded(), geometry.model.expanded() * 2, cudaMemcpyDeviceToDevice, stream), "held");
    if (mtp) {
        const std::uint64_t last = std::min<std::uint64_t>(p0 + rows, position - 1);  // pairs i in [p0, last)
        if (last > p0) {
            const auto cnt = static_cast<std::uint32_t>(last - p0);
            for (std::uint32_t r = 0; r < cnt; ++r) next_pinned[seg.offset + r] = tokens[p0 + r + 1];
            ck(cudaMemcpyAsync(mtp_next + seg.offset, next_pinned + seg.offset, std::uint64_t{cnt} * 4, cudaMemcpyHostToDevice, stream), "mtp next");
            // these rows only feed draft chains, so the first verify window need not wait for them: the prompt's last block
            // records its call in place; an earlier block copies its inputs to the stash (the next block rewrites the block
            // buffers) when it fits, else the stash settles first and the block launches inline (call order unchanged)
            const std::uint64_t stashed = mtp_defer.stashed_rows();
            const bool stash_ok = defer_mtp && mtp_stash_enabled() && p0 + rows < position &&
                (qmd::stash_block(true, p0, rows, position, stashed, cnt, mtp_stash_rows) ||
                 (stashed == 0 && mtp_stash_reserve(qmd::stash_rows_for(p0, position, rows)) &&
                  qmd::stash_block(true, p0, rows, position, 0, cnt, mtp_stash_rows)));
            if (qmd::defer_block(defer_mtp, p0, rows, position)) {
                mtp_defer.session = &S;
                mtp_defer.first = p0;
                mtp_defer.count = cnt;
                mtp_defer.mma = cfg.forms.mtp_mma;
                mtp_defer.in_block = true;
            } else if (stash_ok) {
                ck(cudaMemcpyAsync(mtp_stash + stashed * geometry.model.expanded(), block_tap(), std::uint64_t{cnt} * geometry.model.expanded() * 2, cudaMemcpyDeviceToDevice,
                                   stream), "MTP stash rows");
                ck(cudaMemcpyAsync(mtp_stash_next + stashed, mtp_next, std::uint64_t{cnt} * 4, cudaMemcpyDeviceToDevice, stream),
                   "MTP stash next");
                mtp_defer.session = &S;
                mtp_defer.stashed.push_back({p0, cnt, stashed, cfg.forms.mtp_mma});
            } else {
                if (defer_mtp && !mtp_defer.stashed.empty()) mtp_settle();
                pm::launch_mtp_cache_rows(mtp_weights(), pm::MtpRounding{.mma = cfg.forms.mtp_mma},
                                          block_tap() + std::uint64_t{seg.offset} * geometry.model.expanded(), mtp_next + seg.offset, cnt, p0, S.mtp_kv,
                                          S.mtp_index, mtp_ws, mtp_status, tables, stream);
            }
        }
    }
}

bool Prefill::Impl::mtp_stash_reserve(std::uint64_t rows) {
    if (rows <= mtp_stash_rows) return true;
    if (!mtp_defer.stashed.empty()) return false;  // pending calls read the current stash
    const auto bytes = qmd::stash_bytes(rows, geometry.model.expanded());
    try {
        tiered::require_budget(bytes, "MTP stash");
        strix::cuda::require_vram(bytes, "MTP stash");
    } catch (const std::exception&) {
        return false;  // no room: the blocks launch inline, as without the stash
    }
    std::uint16_t* tap_rows = nullptr;
    std::uint32_t* next = nullptr;
    if (cudaMalloc(&tap_rows, rows * geometry.model.expanded() * 2) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaMalloc(&next, rows * 4) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaFree(tap_rows);
        return false;
    }
    if (mtp_stash) cudaFree(mtp_stash);  // synchronous: settled calls on the old stash have finished
    if (mtp_stash_next) cudaFree(mtp_stash_next);
    mtp_stash = tap_rows;
    mtp_stash_next = next;
    mtp_stash_rows = rows;
    return true;
}

void Prefill::Impl::mtp_settle() {
    if (!mtp_defer.session) return;
    const auto d = std::move(mtp_defer);
    mtp_defer = {};
    for (const auto& s : d.stashed)
        pm::launch_mtp_cache_rows(mtp_weights(), pm::MtpRounding{.mma = s.mma}, mtp_stash + s.row * geometry.model.expanded(), mtp_stash_next + s.row, s.count,
                                  s.first, d.session->mtp_kv, d.session->mtp_index, mtp_ws, mtp_status, tables, stream);
    if (d.in_block)
        pm::launch_mtp_cache_rows(mtp_weights(), pm::MtpRounding{.mma = d.mma}, block_tap(), mtp_next, d.count, d.first, d.session->mtp_kv,
                                  d.session->mtp_index, mtp_ws, mtp_status, tables, stream);
    mtp_inflight = true;
}

bool Prefill::mtp_deferred(SessionId session) const {
    return impl_->mtp_defer.session == &impl_->session(session);
}

void Prefill::mtp_settle(SessionId session) {
    auto& m = *impl_;
    m.mtp_on(qmd::Use::read_rows, m.session(session));
}

std::uint64_t Prefill::prefill_chunk(SessionId session, const std::vector<std::uint32_t>& tokens, std::uint64_t position,
                                     std::uint64_t from, std::uint32_t max_rows) {
    auto& m = *impl_;
    auto& S = m.session(session);
    if (m.cohort_open) throw std::logic_error("prefill_chunk() with an open decode window");
    if (S.prefilling || m.pre_session) throw std::logic_error("prefill_chunk() while an overlapped chunk is in flight");
    if (m.window || m.table_mode || m.qsa_cut || m.after_layer) throw std::logic_error("prefill_chunk() inside a decode window or capture");
    if (m.cfg.export_state) throw std::logic_error("prefill_chunk() needs Config::export_state = false");
    if (position > tokens.size() || position == 0 || from >= position) throw std::invalid_argument("prefill chunk out of range");
    if (position > S.capacity) throw std::invalid_argument("prompt longer than the session's capacity");
    if (from != 0 && from != S.length) throw std::invalid_argument("prefill chunk does not continue the session");
    // the block buffers are rewritten: a deferred MTP call runs first, unless it is this session's and the state restarts
    m.mtp_on(qmd::Use::engine_block, S, from == 0);
    const auto rows = m.prefill_enqueue(S, tokens, position, from, max_rows, m.cfg.defer_prompt_mtp);
    if (m.tier) m.tier_step_end(from + rows);
    else ck(cudaStreamSynchronize(m.stream), "prefill chunk");
    m.commit_tail.synced();
    m.mtp_inflight = false;
    S.length = from + rows;
    if (S.tap_observer) S.tap_observer->commit_through(S.length);
    return S.length;
}

serve::PrefillGroupCapacity Prefill::prefill_group_capacity(std::uint32_t member_rows) const noexcept {
    const auto& m = *impl_;
    const auto& forms = m.cfg.forms;
    const serve::PrefillGroupRestriction restrictions[] = {
        {!m.cfg.decode, "no-resident-decode-state"},
        {m.cfg.export_state, "prefill-export-state"},
        {m.tier != nullptr, "tiered-expert-residency"},
        {m.route_policy.enabled, "alternate-route-storage"},
    };
    const serve::PrefillGroupRestriction tall[] = {
        {m.cfg.expert_narrow.has_value(), "width-dependent-expert-arithmetic"},
        {m.cfg.expert_arithmetic != qwen_packs::ExpertArithmetic::incumbent, "alternate-expert-arithmetic"},
        {static_cast<bool>(m.cfg.prefill_allocation), "row-dependent-lowbit-prefill"},
        {forms.hc_mma, "tall-group-hc-mma-unqualified"},
        {forms.qsa_mma, "tall-group-qsa-mma-unqualified"},
        {forms.moe_mma, "tall-group-moe-mma-unqualified"},
        {forms.ple_a8, "tall-group-ple-a8-unqualified"},
    };
    return serve::padded_prefill_group_capacity(kMaxStepRows, m.cap, kFixedPrefillGroupRows, 8U,
                                               member_rows, restrictions, tall);
}

std::uint32_t Prefill::prefill_group_rows(std::uint32_t member_rows) const noexcept {
    return static_cast<std::uint32_t>(prefill_group_capacity(member_rows).rows);
}

void Prefill::prefill_group(std::span<const PrefillMember> members) {
    auto& m = *impl_;
    if (members.size() < 2U || members.size() > kMaxStepRows)
        throw std::logic_error("prefill_group: invalid member count");
    const auto capacity = prefill_group_capacity(members.front().rows);
    if (capacity.members < 2U) {
        serve::report_prefill_group_refusal(capacity.reason);
        throw std::logic_error(std::string("prefill_group: ") + capacity.reason);
    }
    if (m.cohort_open || m.pre_session || m.window || m.table_mode || m.qsa_cut || m.after_layer) {
        serve::report_prefill_group_refusal("incompatible-prefill-window");
        throw std::logic_error("prefill_group: incompatible window");
    }
    const auto limit = capacity.rows;
    const bool short_form = members.front().rows <= kFixedPrefillGroupRows;
    std::array<Segment, kMaxStepRows> segments{};
    std::uint32_t rows = 0, count = 0;
    for (const auto& member : members) {
        auto& state = m.session(member.session);
        if (state.window_open || state.prefilling || member.end > member.tokens.size() || member.end > state.capacity ||
            member.from >= member.end || (member.from != 0 && member.from != state.length) ||
            member.rows == 0 || member.rows > member.end - member.from || member.rows > limit - rows ||
            (member.rows <= kFixedPrefillGroupRows) != short_form ||
            std::any_of(segments.begin(), segments.begin() + count, [&](const auto& seg) { return seg.s == &state; }))
            throw std::invalid_argument("prefill_group: invalid prompt member");
        if (state.image && member.from < state.image->boundary()) {  // image prompt rows: one session per block
            serve::report_prefill_group_refusal("image-prompt-rows");
            throw std::logic_error("prefill_group: a member is below its image prompt's boundary");
        }
        segments[count++] = {&state, m.tok_pinned + rows, member.from, member.rows, rows};
        rows += member.rows;
    }
    try {
        // Settle any predictor work that still reads the old block before rewriting its inputs.
        m.mtp_settle();
        for (std::size_t i = 0; i < members.size(); ++i) {
            const auto& member = members[i];
            const auto& seg = segments[i];
            if (seg.p0 == 0) m.prefill_reset(*seg.s, member.end);
            std::memcpy(m.tok_pinned + seg.offset, member.tokens.data() + seg.p0,
                        std::size_t{seg.rows} * sizeof(std::uint32_t));
        }
        m.run_block(segments.data(), count, std::max(kFixedPrefillGroupRows, round_up(rows, 8U)));
        for (std::size_t i = 0; i < members.size(); ++i)
            m.prefill_draft(segments[i], members[i].tokens, members[i].end, false);
        ck(cudaStreamSynchronize(m.stream), "grouped prefill chunk");
        m.commit_tail.synced();
        m.mtp_inflight = false;
        for (const auto& seg : std::span(segments).first(count)) {
            seg.s->length = seg.p0 + seg.rows;
            if (seg.s->tap_observer) seg.s->tap_observer->commit_through(seg.s->length);
        }
    } catch (...) {
        (void)cudaStreamSynchronize(m.stream);
        m.commit_tail.synced();
        m.mtp_inflight = false;
        for (const auto& seg : std::span(segments).first(count)) m.poison(*seg.s);
        throw;
    }
}

// Frees every buffer, staging block and the stream of a BlockFields set (null members are skipped).
void Prefill::Impl::free_block(BlockFields& b) noexcept {
    void* dev[] = {b.ids, b.emb, b.wide_a, b.wide_b, b.hidden, b.step_out, b.injection, b.normalized, b.codes, b.deltas, b.gdn_rows,
                   b.gdn_scratch, b.q_gate, b.qk, b.qv, b.index_q, b.index_k, b.attn_out, b.logits, b.routes, b.route_w, b.shared_out,
                   b.routed_out, b.combined, b.shared_ws, b.moe_sums, b.moe_status, b.moe_acc, b.moe_ddeltas, b.moe_raw, b.moe_codes,
                   b.moe_dcodes, b.moe_deltas, b.moe_dsums, b.moe_inter, b.csr.summary, b.csr.offsets, b.csr.touched, b.csr.rows,
                   b.csr.slots, b.csr.batch_experts, b.csr.batch_begins, b.csr.tile_count, b.csr.tile_experts, b.csr.tile_begins, b.tap,
                   b.ple_ids, b.ple_rows, b.ple_keys, b.ple_values, b.ple_gates, b.ple_status, b.mtp_ws, b.mtp_next, b.mtp_status};
    for (void* d : dev) if (d) cudaFree(d);
    if (b.wide_a_f32) cudaFree(b.wide_a_f32);
    if (b.wide_b_f32) cudaFree(b.wide_b_f32);
    if (b.router_f32) cudaFree(b.router_f32);
    void* host[] = {b.ple_ids_host, b.tok_pinned, b.next_pinned};
    for (void* h : host) if (h) cudaFreeHost(h);
    if (b.qws.pooled_keys || b.qws.block_scores || b.qws.selected || b.qws.scores) qsa::free_workspace(b.qws);
    if (b.stream) cudaStreamDestroy(b.stream);
    b = BlockFields{};
}

void Prefill::enable_prefill_overlap(std::uint32_t max_rows) {
    auto& m = *impl_;
    qwen_route::require_composition(m.route_policy.enabled, qwen_route::Composition::overlap);
    if (m.tier) throw std::logic_error("prefill overlap is not available with tiered expert residency (one host exchange serves one stream)");
    if (!m.cfg.decode || m.cfg.export_state) throw std::logic_error("prefill overlap needs a decode engine with export_state = false");
    if (m.cohort_open || m.window || m.table_mode || m.qsa_cut || m.after_layer)
        throw std::logic_error("enable_prefill_overlap() inside a decode window");
    if (m.pre) return;
    const auto rows = round_up(std::clamp<std::uint32_t>(max_rows, 16U, m.cap), 16U);
    const auto qsa_chunk = m.qws.chunk_rows;  // the same QSA chunking as the engine set
    cudaEvent_t start = nullptr, end = nullptr;
    ck(cudaEventCreate(&start), "prefill event");
    if (const auto e = cudaEventCreate(&end); e != cudaSuccess) {
        cudaEventDestroy(start);
        ck(e, "prefill event");
    }
    auto set = std::make_unique<BlockFields>();
    std::swap(static_cast<BlockFields&>(m), *set);  // m's BlockFields empty, `set` holds the engine's set
    try {
        m.allocate_block(rows, qsa_chunk, false);
        ck(cudaStreamCreateWithPriority(&m.stream, cudaStreamNonBlocking, m.stream_priority_low), "prefill stream");
    } catch (...) {
        Impl::free_block(static_cast<BlockFields&>(m));  // what was allocated so far
        std::swap(static_cast<BlockFields&>(m), *set);   // the engine set back
        cudaEventDestroy(start);
        cudaEventDestroy(end);
        throw;
    }
    std::swap(static_cast<BlockFields&>(m), *set);  // the engine's set back; `set` now holds the prefill set
    m.pre_start = start;
    m.pre_end = end;
    m.pre = std::move(set);
}

bool Prefill::prefill_overlap() const { return impl_->pre != nullptr; }

std::uint32_t Prefill::prefill_overlap_rows() const { return impl_->pre ? impl_->pre->cap : 0U; }

void Prefill::prefill_chunk_async(SessionId session, const std::vector<std::uint32_t>& tokens, std::uint64_t position,
                                  std::uint64_t from, std::uint32_t max_rows) {
    auto& m = *impl_;
    auto& S = m.session(session);
    if (!m.pre) throw std::logic_error("prefill_chunk_async() needs enable_prefill_overlap()");
    // run_block reads window / table_mode / qsa_cut / after_layer from the engine: an enqueue inside a decode window or a
    // capture would write the window's shared buffers (win_rows, moe_sticky, seg_table) or record into the capture
    if (m.cohort_open || m.window || m.table_mode || m.qsa_cut || m.after_layer)
        throw std::logic_error("prefill_chunk_async() inside a decode window or capture");
    if (m.pre_session) throw std::logic_error("prefill_chunk_async(): a chunk is already in flight");
    if (S.window_open || S.prefilling) throw std::logic_error("prefill_chunk_async() on a session in a window");
    if (m.cfg.export_state) throw std::logic_error("prefill_chunk() needs Config::export_state = false");
    if (position > tokens.size() || position == 0 || from >= position) throw std::invalid_argument("prefill chunk out of range");
    if (position > S.capacity) throw std::invalid_argument("prompt longer than the session's capacity");
    if (from != 0 && from != S.length) throw std::invalid_argument("prefill chunk does not continue the session");
    // this session's deferred MTP rows: discarded by a fresh state, else launched on the engine stream (other rows than
    // the chunk's; the prefill set's buffers are its own)
    m.mtp_on(qmd::Use::async_block, S, from == 0);
    // An async commit tail on m.stream may still be writing session buffers (GDN/PLE/MTP/held); drain before launching
    // on the separate overlap stream m.pre->stream to prevent a cross-stream data race.
    if (m.commit_tail.verify_needs_sync()) {
        const auto qs = cudaStreamQuery(m.stream);
        if (qs != cudaSuccess && qs != cudaErrorNotReady) ck(qs, "prefill async commit tail");
        if (qs == cudaErrorNotReady) ck(cudaStreamSynchronize(m.stream), "prefill async commit tail");
        m.commit_tail.synced();
    }
    // enqueue with the prefill set swapped in: every launch reads the prefill stream and buffers; nothing is shared with
    // the decode windows (the session is in no window until prefill_wait()).
    std::swap(static_cast<BlockFields&>(m), *m.pre);
    std::uint32_t rows = 0;
    try {
        ck(cudaEventRecord(m.pre_start, m.stream), "prefill start");
        rows = m.prefill_enqueue(S, tokens, position, from, max_rows);
        ck(cudaEventRecord(m.pre_end, m.stream), "prefill end");
    } catch (...) {
        cudaStreamSynchronize(m.stream);
        std::swap(static_cast<BlockFields&>(m), *m.pre);
        S.length = 0;  // partial chunk: a new prefill is needed
        throw;
    }
    std::swap(static_cast<BlockFields&>(m), *m.pre);
    S.prefilling = true;
    m.pre_session = &S;
    m.pre_length = from + rows;
}

std::optional<PrefillChunk> Prefill::prefill_poll() {
    auto& m = *impl_;
    if (!m.pre_session) throw std::logic_error("prefill_poll() without a chunk in flight");
    const auto e = cudaEventQuery(m.pre_end);
    if (e == cudaErrorNotReady) return std::nullopt;  // still running: the session stays excluded, nothing changes
    if (e != cudaSuccess) (void)cudaGetLastError();   // prefill_wait reports the failure and poisons the session
    return prefill_wait();                            // complete: finalize exactly as the blocking path
}

bool Prefill::prefill_pending() const { return impl_->pre_session != nullptr; }

PrefillChunk Prefill::prefill_wait() {
    auto& m = *impl_;
    if (!m.pre_session) throw std::logic_error("prefill_wait() without a chunk in flight");
    auto& S = *m.pre_session;
    m.pre_session = nullptr;
    S.prefilling = false;
    const auto e = cudaEventSynchronize(m.pre_end);
    if (e != cudaSuccess) {
        S.length = 0;
        ck(e, "prefill chunk");
    }
    float ms = 0.0F;
    ck(cudaEventElapsedTime(&ms, m.pre_start, m.pre_end), "prefill chunk time");
    S.length = m.pre_length;
    if (S.tap_observer) S.tap_observer->commit_through(S.length);
    return PrefillChunk{S.length, static_cast<double>(ms)};
}

Draft Prefill::draft(std::uint32_t pending, std::uint32_t depth, float min_probability) {
    return draft(0, pending, depth, min_probability);
}

Draft Prefill::draft(SessionId session, std::uint32_t pending, std::uint32_t depth, float min_probability) {
    if (!impl_->cfg.diagnostic_bf16_mtp)
        qwen_route::require_composition(impl_->route_policy.enabled, qwen_route::Composition::mtp_sidecar);
    auto& m = *impl_;
    auto& S = m.session(session);
    m.mtp_on(qmd::Use::read_rows, S);  // the chain reads the prompt's MTP rows (stream order)
    if (m.cfg.diagnostic_bf16_mtp && (pending >= hc::kVocab || !std::isfinite(min_probability) || min_probability < 0 || min_probability > 1))
        throw std::invalid_argument("MTP diagnostic pending/probability");
    if (S.prefilling) throw std::logic_error("draft() on a session with a prefill chunk in flight");
    if (!S.held) throw std::logic_error("draft() needs Config::decode and an MTP sidecar");
    if (m.cohort_open) throw std::logic_error("draft() with an open window");
    if (S.length == 0) throw std::logic_error("draft() before run()");
    depth = std::min(depth, kMaxStepRows - 1U);
    // the window that verifies these drafts covers positions [length, length + depth]
    const std::uint64_t room = S.capacity > S.length ? S.capacity - S.length - 1U : 0U;
    depth = static_cast<std::uint32_t>(std::min<std::uint64_t>(depth, room));
    Draft out;
    if (depth == 0) return out;
    const auto t_chain = std::chrono::steady_clock::now();
    const auto mw = [&](const char* n) { return m.mw.get(impl_->geometry.mtp_name("") + n); };
    const auto mwf = [&](const char* n) { return static_cast<const float*>(mw(n)); };
    const auto mwts = m.mtp_weights();
    const auto views = pm::mtp_workspace_views(m.mtp_ws, 1);
    const std::uint16_t* source = S.held;  // h_{L-1}, then the chain's wide state
    std::uint16_t* wide_attn = m.draft_wide;
    std::uint16_t* wide_mlp = m.draft_wide + impl_->geometry.model.expanded();
    std::uint16_t* wide_src = m.draft_wide + 2 * impl_->geometry.model.expanded();
    static const bool per_step_sync = strix::envcfg::flag("STRIX_QRTX_DRAFT_SYNC", false);
    const auto mix = [&](const std::uint16_t* in, const float* norm, const float* inject, const hc::HcPacked& packed) {
        hc::HcMixArgs a;
        a.input = in; a.norm = norm; a.inject = inject; a.packed = packed; a.rows = 1;
        a.normalized = m.normalized; a.injection = m.injection; a.output = m.hidden;
        a.workspace_layout = hc::HcWorkspaceLayout::automatic;
        hc::hc_mix(a, m.tables, m.stream);
    };
    // The whole chain as one graph replay: the same launches with the QSA cores on device maps and the cache positions read
    // from device memory (the eager chain runs once per key first; any position, pooled state or token replays it).
    qsa::MultiShape dshape{};
    const std::uint32_t one_row = 1;
    const std::vector<std::uint32_t> ends = per_step_sync ? std::vector<std::uint32_t>{depth} : m.draft_split.segment_ends(depth, S.draft_full);
    if (ends.size() > 1) ++m.draft_split_runs;
    bool stopped = false;
    std::uint32_t launched = 0, turns = 0;  // steps launched / segments after the first that ran (receipt tally)
    for (std::size_t seg = 0; seg < ends.size() && !stopped; ++seg) {
    const std::uint32_t k0 = seg ? ends[seg - 1] : 0U, k1 = ends[seg];
    if (k0 > 0) ++m.draft_second_runs, ++turns;
    launched += k1 - k0;
    source = k0 ? wide_src : S.held;  // segment 2 continues from the chain's wide state and m.draft_token on the device
    const Impl::DraftKey dkey{reinterpret_cast<std::uintptr_t>(S.held), reinterpret_cast<std::uintptr_t>(S.mtp_kv),
                              reinterpret_cast<std::uintptr_t>(S.mtp_index), reinterpret_cast<std::uintptr_t>(S.mtp_pooled),
                              depth | k0 << 8U | k1 << 16U};
    cudaGraphExec_t dexec = nullptr;
    bool capture = false;
    // stream idle, or only an async commit tail in flight (it reads none of the pinned inputs written below; every earlier
    // chain synchronised before returning), and no deferred MTP rows (strix/spec/commit_tail.hpp)
    const auto draft_qs = cudaStreamQuery(m.stream);
    if (draft_qs != cudaSuccess && draft_qs != cudaErrorNotReady) ck(draft_qs, "draft stream");
    if (draft_qs == cudaSuccess) {
        m.commit_tail.synced();
        m.mtp_inflight = false;
    }
    if (m.use_graphs && m.qsa_graph && m.draft_graph && !per_step_sync && S.mtp_pooled &&
        m.commit_tail.draft_replay_ok(draft_qs == cudaSuccess, m.mtp_inflight) &&
        qsa::graph_shape(&one_row, 1, m.qws, dshape)) {
        const auto it = m.draft_graphs.find(dkey);
        if (it != m.draft_graphs.end()) {
            dexec = it->second.exec;
            it->second.used = ++m.graph_clock;
        } else if (m.draft_warmed.count(dkey)) {
            capture = true;
        } else {
            if (m.draft_warmed.size() > 4096) m.draft_warmed.clear();
            m.draft_warmed[dkey] = 1;
        }
    }
    const std::uint32_t valid_before = S.mtp_pooled_valid;
    try {
    if (dexec || capture) {  // this chain's inputs (stream idle or only commit tail in flight: no copy of an earlier replay is in flight)
        for (std::uint32_t k = k0; k < k1; ++k) {
            m.draft_pos_pinned[k] = S.length - 1 + k;
            const qsa::SegmentState st{1, S.length - 1 + k, qsa::LayerState{S.mtp_kv, S.mtp_index, S.mtp_pooled, &S.mtp_pooled_valid}};
            qsa::prepare_replay(&st, 1, m.qws, m.qsa_maps_pinned[impl_->geometry.model.qsa_layers() + k]);
        }
        std::memcpy(m.draft_pos_pinned + kMaxStepRows, &pending, 4);
    } else if (k0 == 0) {
        std::memcpy(m.draft_pos_pinned + kMaxStepRows, &pending, 4);
        ck(cudaMemcpyAsync(m.draft_token, m.draft_pos_pinned + kMaxStepRows, 4, cudaMemcpyHostToDevice, m.stream), "draft pending");
    }
    if (capture) {
        if (draft_qs == cudaErrorNotReady) {
            ck(cudaStreamSynchronize(m.stream), "draft capture commit tail");
            m.commit_tail.synced();
        }
        ck(cudaStreamBeginCapture(m.stream, cudaStreamCaptureModeRelaxed), "begin draft capture");
        if (k0 == 0)
            ck(cudaMemcpyAsync(m.draft_token, m.draft_pos_pinned + kMaxStepRows, 4, cudaMemcpyHostToDevice, m.stream), "draft pending");
        ck(cudaMemcpyAsync(m.draft_pos, m.draft_pos_pinned, kMaxStepRows * sizeof(std::uint64_t), cudaMemcpyHostToDevice, m.stream),
           "draft positions");
        ck(cudaMemcpyAsync(m.qsa_maps + impl_->geometry.model.qsa_layers() + k0, m.qsa_maps_pinned + impl_->geometry.model.qsa_layers() + k0, (k1 - k0) * sizeof(*m.qsa_maps), cudaMemcpyHostToDevice,
                           m.stream),
           "draft qsa maps");
    }
    for (std::uint32_t k = k0; k < (dexec ? k0 : k1); ++k) {
        const std::uint64_t pos = S.length - 1 + k;
        // input fusion (enorm/hnorm/eh_proj) -> the MTP wide row; also stores a provisional cache row at pos
        pm::launch_mtp_cache_rows(mwts, pm::MtpRounding{}, source, m.draft_token, 1, pos, S.mtp_kv, S.mtp_index, m.mtp_ws,
            m.mtp_status, m.tables, m.stream, capture ? m.draft_pos + k : nullptr);
        mix(views.fused, mwf("hc_attn_norm.weight"), m.mtp_attn_inject, m.mtp_hc_attn);
        dn::Site in;
        in.store = dn::Store::f32_round_bf16;
        in.width = impl_->geometry.model.hidden;
        in.segments = 3;
        in.segment[0] = {mw("attn_q.weight"), qsa::kQGateWidth, m.q_gate, qsa::kQGateWidth};
        in.segment[1] = {mw("attn_k.weight"), qsa::kKvWidth, m.qk, qsa::kKvWidth};
        in.segment[2] = {mw("attn_v.weight"), qsa::kKvWidth, m.qv, qsa::kKvWidth};
        ck(dn::quantize_project(m.stream, in, 1, dn::Input::bf16, m.hidden, impl_->geometry.model.hidden, m.codes, m.deltas, m.cap), "draft qkv");
        const qsa::RowBuffers rb{m.hidden, m.q_gate, m.qk, m.qv, m.index_q, m.index_k, m.attn_out};
        const qsa::LayerWeights lw{static_cast<const std::uint16_t*>(mw("indexer.q_proj.weight")),
                                   static_cast<const std::uint16_t*>(mw("indexer.k_proj.weight")), mwf("attn_q_norm.weight"),
                                   mwf("attn_k_norm.weight"), mwf("indexer.q_norm.weight"), mwf("indexer.k_norm.weight")};
        if (capture)
            qsa::layer_core_device(rb, m.qsa_maps + impl_->geometry.model.qsa_layers() + k, dshape, lw, m.rope, m.tables, m.qws, m.stream);
        else
            qsa::layer_core(rb, 1, pos, lw, qsa::LayerState{S.mtp_kv, S.mtp_index, S.mtp_pooled, &S.mtp_pooled_valid}, m.rope,
                m.tables, m.qws, m.stream);
        dn::Site o;
        o.store = dn::Store::bf16;
        o.width = qsa::kAttnWidth;
        o.segments = 1;
        o.segment[0] = {mw("attn_output.weight"), impl_->geometry.model.hidden, m.step_out, impl_->geometry.model.hidden};
        ck(dn::quantize_project(m.stream, o, 1, dn::Input::f32, m.attn_out, qsa::kAttnWidth, m.codes, m.deltas, m.cap), "draft o");
        hc::inject(views.fused, m.step_out, m.injection, 1, wide_attn, m.stream);
        mix(wide_attn, mwf("hc_ffn_norm.weight"), m.mtp_ffn_inject, m.mtp_hc_ffn);
        hc::route_logits(m.hidden, mwf("ffn_gate_inp.weight"), 1, m.logits, m.stream);
        hc::route_select(m.logits, 1, impl_->geometry.model.top_k, true, m.tables, m.routes, m.route_w, m.stream);
        dn::SharedExpert sw;
        sw.gate_q8 = mw("ffn_gate_shexp.weight");
        sw.up_q8 = mw("ffn_up_shexp.weight");
        sw.down_q8 = mw("ffn_down_shexp.weight");
        sw.scalar = mwf("ffn_gate_inp_shexp.weight");
        ck(dn::shared_expert(m.stream, 1, sw, m.hidden, impl_->geometry.model.hidden, m.shared_ws, 2U * impl_->geometry.model.shared_ffn, m.shared_out, impl_->geometry.model.hidden, m.codes, m.deltas, m.cap,
            m.tables), "draft shared expert");
        md::routed_q8_one_row(m.hidden, m.routes, m.route_w, mw("ffn_gate_exps.weight"), mw("ffn_up_exps.weight"),
            mw("ffn_down_exps.weight"), m.draft_scratch, m.routed_out, m.stream);
        static const bool decode_fuse = strix::envcfg::flag("STRIX_QRTX_DECODE_FUSE", false);
        if (decode_fuse) {
            hc::combine_inject(wide_attn, m.shared_out, m.routed_out, m.injection, 1, wide_mlp, m.stream);
        } else {
            hc::combine(m.shared_out, m.routed_out, 1, m.combined, m.stream);
            hc::inject(wide_attn, m.combined, m.injection, 1, wide_mlp, m.stream);
        }
        mix(wide_mlp, mwf("nextn.hc_head_norm.weight"), nullptr, m.mtp_hc_head);
        if (m.draft_screen && m.draft_screen->usable()) {
            namespace hs = strix::cuda::core::head_screened;
            const unsigned width = impl_->geometry.model.hidden;
            ck(hs::launch_widen_bf16_rows(m.hidden, 1U, width, width, m.draft_screen_x, width, m.stream), "draft head widen");
            ck(m.draft_screen->enqueue_draft(m.draft_screen_x, m.draft_ids, m.draft_sel + 2 * k, 2U, m.draft_token,
                                             m.stream, 1U, width),
               "draft head screened");
        } else {
            hc::lm_head(m.hidden, m.draft_head, m.draft_vocab, m.draft_logits, m.stream);
            md::select(m.draft_logits, m.draft_vocab, m.draft_ids, m.draft_sel + 2 * k, m.draft_token, m.stream);
        }
        ck(cudaMemcpyAsync(wide_src, wide_mlp, impl_->geometry.model.expanded() * 2, cudaMemcpyDeviceToDevice, m.stream), "draft state");
        source = wide_src;
        if (!per_step_sync) continue;
        ck(cudaMemcpyAsync(m.draft_sel_pinned, m.draft_sel + 2 * k, 8, cudaMemcpyDeviceToHost, m.stream), "draft read");
        ck(cudaStreamSynchronize(m.stream), "draft step");
        m.commit_tail.synced();
        m.mtp_inflight = false;
        float probability;
        std::memcpy(&probability, &m.draft_sel_pinned[1], 4);
        out.tokens.push_back(m.draft_sel_pinned[0]);
        out.probability.push_back(probability);
        if (probability < min_probability) { stopped = true; break; }  // the node keeps the low draft and stops after it
    }
    if (capture) {
        cudaGraph_t graph = nullptr;
        ck(cudaStreamEndCapture(m.stream, &graph), "end draft capture");
        const auto st = ::strix::device::native::instantiate_segment_graph(&dexec, graph, 0);
        cudaGraphDestroy(graph);
        ck(st, "draft graph instantiate");
        while (m.draft_graphs.size() >= 64) {
            auto lru = m.draft_graphs.begin();
            for (auto g = m.draft_graphs.begin(); g != m.draft_graphs.end(); ++g) if (g->second.used < lru->second.used) lru = g;
            cudaGraphExecDestroy(lru->second.exec);
            m.draft_graphs.erase(lru);
        }
        m.draft_graphs[dkey] = Impl::DraftGraph{dexec, ++m.graph_clock};
        m.draft_warmed.erase(dkey);
        ++m.draft_captures;
    }
    if (dexec) {
        ck(cudaGraphLaunch(dexec, m.stream), "draft graph launch");
        ++m.draft_replays;
    }
    } catch (...) {
        if (capture) {
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(m.stream, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) {
                cudaGraph_t graph = nullptr;
                cudaStreamEndCapture(m.stream, &graph);
                if (graph) cudaGraphDestroy(graph);
            }
        }
        if (dexec || capture) S.mtp_pooled_valid = valid_before;  // nothing of this chain ran
        throw;
    }
    if (!per_step_sync) {
        // every step was launched back to back; one pinned D2H read + sync (avoids pageable D2H bounce/double-sync)
        ck(cudaMemcpyAsync(m.draft_sel_pinned, m.draft_sel + 2 * k0, std::uint64_t{k1 - k0} * 8, cudaMemcpyDeviceToHost, m.stream), "draft read");
        ck(cudaStreamSynchronize(m.stream), "draft chain");
        m.commit_tail.synced();
        m.mtp_inflight = false;
        for (std::uint32_t k = k0; k < k1; ++k) {
            float probability;
            std::memcpy(&probability, &m.draft_sel_pinned[2 * (k - k0) + 1], 4);
            out.tokens.push_back(m.draft_sel_pinned[2 * (k - k0)]);
            out.probability.push_back(probability);
            if (probability < min_probability) { stopped = true; break; }
        }
    }
    }  // segments
    if (!per_step_sync) m.draft_split.note(static_cast<std::uint32_t>(out.tokens.size()), launched, turns, S.draft_full);
    S.draft_full = out.tokens.size() == depth ? 1U : 0U;
    m.draft_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_chain).count());
    return out;
}

std::vector<Draft> Prefill::draft_cohort(const std::vector<DraftRequest>& requests) {
    qwen_route::require_composition(impl_->route_policy.enabled, qwen_route::Composition::mtp_sidecar);
    auto& m = *impl_;
    if (m.cohort_open) throw std::logic_error("draft() with an open window");
    for (const auto& r : requests) m.mtp_on(qmd::Use::read_rows, m.session(r.session));  // the chains read the prompts' MTP rows
    std::vector<Draft> out(requests.size());
    // chains by descending depth: the chains still running at step k are a prefix (rows 0 .. active(k) - 1)
    std::vector<std::uint32_t> order, depth(requests.size(), 0);
    std::vector<SessionState*> ss(requests.size(), nullptr);
    for (std::uint32_t i = 0; i < requests.size(); ++i) {
        auto& S = m.session(requests[i].session);
        for (std::uint32_t j = 0; j < i; ++j) if (ss[j] == &S) throw std::invalid_argument("draft_cohort: session twice");
        ss[i] = &S;
        if (requests[i].depth == 0) continue;  // no chain: nothing to check
        if (!S.held) throw std::logic_error("draft() needs Config::decode and an MTP sidecar");
        if (S.prefilling) throw std::logic_error("draft() on a session with a prefill chunk in flight");
        if (S.length == 0) throw std::logic_error("draft() before run()");
        const std::uint64_t room = S.capacity > S.length ? S.capacity - S.length - 1U : 0U;
        depth[i] = static_cast<std::uint32_t>(std::min<std::uint64_t>(std::min(requests[i].depth, kMaxStepRows - 1U), room));
        if (depth[i] > 0) order.push_back(i);
    }
    if (order.size() > kMaxStepRows) throw std::invalid_argument("draft_cohort: more than 8 chains");
    // one chain, or more chains than the block's row buffers hold: the per-session path itself
    if (order.size() <= 1 || order.size() > m.cap) {
        for (const auto i : order) out[i] = draft(requests[i].session, requests[i].pending, depth[i], requests[i].min_probability);
        return out;
    }
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return depth[a] > depth[b]; });
    const auto chains = static_cast<std::uint32_t>(order.size());
    const std::uint32_t steps = depth[order[0]];
    for (std::uint32_t j = 0; j < chains; ++j) m.bd_token_pinned[j] = requests[order[j]].pending;
    ck(cudaMemcpyAsync(m.bd_token, m.bd_token_pinned, chains * 4, cudaMemcpyHostToDevice, m.stream), "draft pending");
    const auto mw = [&](const char* n) { return m.mw.get(impl_->geometry.mtp_name("") + n); };
    const auto mwf = [&](const char* n) { return static_cast<const float*>(mw(n)); };
    const auto mwts = m.mtp_weights();
    const auto views = pm::mtp_workspace_views(m.mtp_ws, 1);
    std::uint16_t* wide_attn = m.bd_wide;
    std::uint16_t* wide_mlp = m.bd_wide + std::uint64_t{kMaxStepRows} * impl_->geometry.model.expanded();
    std::uint16_t* wide_src = m.bd_wide + 2ULL * kMaxStepRows * impl_->geometry.model.expanded();
    const auto mix = [&](const std::uint16_t* in, std::uint32_t rows, const float* norm, const float* inject, const hc::HcPacked& packed) {
        hc::HcMixArgs a;
        a.input = in; a.norm = norm; a.inject = inject; a.packed = packed; a.rows = rows;
        a.normalized = m.normalized; a.injection = m.injection; a.output = m.hidden;
        a.workspace_layout = hc::HcWorkspaceLayout::automatic;
        hc::hc_mix(a, m.tables, m.stream);
    };
    const qsa::LayerWeights lw{static_cast<const std::uint16_t*>(mw("indexer.q_proj.weight")),
                               static_cast<const std::uint16_t*>(mw("indexer.k_proj.weight")), mwf("attn_q_norm.weight"),
                               mwf("attn_k_norm.weight"), mwf("indexer.q_norm.weight"), mwf("indexer.k_norm.weight")};
    for (std::uint32_t k = 0; k < steps; ++k) {
        std::uint32_t a = 0;  // chains still running
        while (a < chains && depth[order[a]] > k) ++a;
        // per chain: input fusion (enorm/hnorm/eh_proj) at its position into its MTP cache, the fused row gathered
        for (std::uint32_t j = 0; j < a; ++j) {
            auto& S = *ss[order[j]];
            const std::uint16_t* source = k == 0 ? S.held : wide_src + std::uint64_t{j} * impl_->geometry.model.expanded();
            pm::launch_mtp_cache_rows(mwts, pm::MtpRounding{}, source, m.bd_token + j, 1, S.length - 1 + k, S.mtp_kv, S.mtp_index,
                m.mtp_ws, m.mtp_status, m.tables, m.stream);
            ck(cudaMemcpyAsync(m.bd_fused + std::uint64_t{j} * impl_->geometry.model.expanded(), views.fused, impl_->geometry.model.expanded() * 2, cudaMemcpyDeviceToDevice, m.stream), "draft fused");
        }
        mix(m.bd_fused, a, mwf("hc_attn_norm.weight"), m.mtp_attn_inject, m.mtp_hc_attn);
        dn::Site in;
        in.store = dn::Store::f32_round_bf16;
        in.width = impl_->geometry.model.hidden;
        in.segments = 3;
        in.segment[0] = {mw("attn_q.weight"), qsa::kQGateWidth, m.q_gate, qsa::kQGateWidth};
        in.segment[1] = {mw("attn_k.weight"), qsa::kKvWidth, m.qk, qsa::kKvWidth};
        in.segment[2] = {mw("attn_v.weight"), qsa::kKvWidth, m.qv, qsa::kKvWidth};
        ck(dn::quantize_project(m.stream, in, a, dn::Input::bf16, m.hidden, impl_->geometry.model.hidden, m.codes, m.deltas, m.cap), "draft qkv");
        for (std::uint32_t j = 0; j < a; ++j) {  // draft attention over the chain's own MTP cache
            auto& S = *ss[order[j]];
            const std::uint64_t r = j;
            const qsa::RowBuffers rb{m.hidden + r * impl_->geometry.model.hidden, m.q_gate + r * qsa::kQGateWidth, m.qk + r * qsa::kKvWidth,
                                     m.qv + r * qsa::kKvWidth, m.index_q + r * qsa::kIndexQWidth, m.index_k + r * qsa::kIndexDim,
                                     m.attn_out + r * qsa::kAttnWidth};
            qsa::layer_core(rb, 1, S.length - 1 + k, lw, qsa::LayerState{S.mtp_kv, S.mtp_index, S.mtp_pooled, &S.mtp_pooled_valid},
                m.rope, m.tables, m.qws, m.stream);
        }
        dn::Site o;
        o.store = dn::Store::bf16;
        o.width = qsa::kAttnWidth;
        o.segments = 1;
        o.segment[0] = {mw("attn_output.weight"), impl_->geometry.model.hidden, m.step_out, impl_->geometry.model.hidden};
        ck(dn::quantize_project(m.stream, o, a, dn::Input::f32, m.attn_out, qsa::kAttnWidth, m.codes, m.deltas, m.cap), "draft o");
        hc::inject(m.bd_fused, m.step_out, m.injection, a, wide_attn, m.stream);
        mix(wide_attn, a, mwf("hc_ffn_norm.weight"), m.mtp_ffn_inject, m.mtp_hc_ffn);
        hc::route_logits(m.hidden, mwf("ffn_gate_inp.weight"), a, m.logits, m.stream);
        hc::route_select(m.logits, a, impl_->geometry.model.top_k, true, m.tables, m.routes, m.route_w, m.stream);
        dn::SharedExpert sw;
        sw.gate_q8 = mw("ffn_gate_shexp.weight");
        sw.up_q8 = mw("ffn_up_shexp.weight");
        sw.down_q8 = mw("ffn_down_shexp.weight");
        sw.scalar = mwf("ffn_gate_inp_shexp.weight");
        ck(dn::shared_expert(m.stream, a, sw, m.hidden, impl_->geometry.model.hidden, m.shared_ws, 2U * impl_->geometry.model.shared_ffn, m.shared_out, impl_->geometry.model.hidden, m.codes, m.deltas, m.cap,
            m.tables), "draft shared expert");
        for (std::uint32_t j = 0; j < a; ++j)
            md::routed_q8_one_row(m.hidden + std::uint64_t{j} * impl_->geometry.model.hidden, m.routes + std::uint64_t{j} * impl_->geometry.model.top_k,
                m.route_w + std::uint64_t{j} * impl_->geometry.model.top_k, mw("ffn_gate_exps.weight"), mw("ffn_up_exps.weight"), mw("ffn_down_exps.weight"),
                m.draft_scratch, m.routed_out + std::uint64_t{j} * impl_->geometry.model.hidden, m.stream);
        static const bool decode_fuse = strix::envcfg::flag("STRIX_QRTX_DECODE_FUSE", false);
        if (decode_fuse) {
            hc::combine_inject(wide_attn, m.shared_out, m.routed_out, m.injection, a, wide_mlp, m.stream);
        } else {
            hc::combine(m.shared_out, m.routed_out, a, m.combined, m.stream);
            hc::inject(wide_attn, m.combined, m.injection, a, wide_mlp, m.stream);
        }
        mix(wide_mlp, a, mwf("nextn.hc_head_norm.weight"), nullptr, m.mtp_hc_head);
        if (m.draft_screen && m.draft_screen->usable() && a <= m.draft_screen->max_lanes()) {
            namespace hs = strix::cuda::core::head_screened;
            const unsigned width = impl_->geometry.model.hidden;
            ck(hs::launch_widen_bf16_rows(m.hidden, a, width, width, m.draft_screen_x, width, m.stream), "draft head widen");
            ck(m.draft_screen->enqueue_draft(m.draft_screen_x, m.draft_ids, m.bd_sel + 2U * k, 2U * kMaxStepRows,
                                             m.bd_token, m.stream, a, width),
               "draft head screened");
        } else {
            hc::lm_head_rows(m.hidden, impl_->geometry.model.hidden, a, m.draft_head, m.draft_vocab, m.bd_logits, m.draft_vocab, m.stream);
            for (std::uint32_t j = 0; j < a; ++j)
                md::select(m.bd_logits + std::uint64_t{j} * m.draft_vocab, m.draft_vocab, m.draft_ids,
                    m.bd_sel + (std::uint64_t{j} * kMaxStepRows + k) * 2, m.bd_token + j, m.stream);
        }
        ck(cudaMemcpyAsync(wide_src, wide_mlp, std::uint64_t{a} * impl_->geometry.model.expanded() * 2, cudaMemcpyDeviceToDevice, m.stream), "draft state");
    }
    const std::size_t sel_words = 2ULL * kMaxStepRows * chains;
    ck(cudaMemcpyAsync(m.bd_sel_pinned, m.bd_sel, sel_words * 4, cudaMemcpyDeviceToHost, m.stream), "draft read");
    ck(cudaStreamSynchronize(m.stream), "draft chains");
    m.commit_tail.synced();
    m.mtp_inflight = false;
    for (std::uint32_t j = 0; j < chains; ++j) {
        const auto i = order[j];
        for (std::uint32_t k = 0; k < depth[i]; ++k) {
            float probability;
            std::memcpy(&probability, &m.bd_sel_pinned[(std::uint64_t{j} * kMaxStepRows + k) * 2 + 1], 4);
            out[i].tokens.push_back(m.bd_sel_pinned[(std::uint64_t{j} * kMaxStepRows + k) * 2]);
            out[i].probability.push_back(probability);
            if (probability < requests[i].min_probability) break;  // the same stop rule as draft()
        }
    }
    return out;
}

}  // namespace strix::cuda::qwen_prefill
