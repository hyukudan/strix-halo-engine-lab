#pragma once

// Internal state of the native GLM engine, shared by its execution phases.
#include <hip/hip_runtime.h>

#include "strix/serve/cohort_passes.hpp"
#include "strix/serve/pair_forward_graph.hpp"
#include "serve/pair_verify_device.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include <atomic>
#include <limits>
#include <array>
#include <exception>
#include "xport/channel_hip.hpp"
#include "exec/hip_run_ahead.hpp"
#include "xport/split_frame.hpp"
#include "xport/communicator_backend.hpp"
#include "glm/xfer/glm_traits.hpp"
#include "glm/rtxpf/import/glm_state_layout.hpp"
// GLM-5.3-Flash engine (see include/strix/glm/engine.hpp, design notes).
//
// Skeleton v1: correctness first. Per layer: mHC pre (Tier A) -> RMSNorm -> attention seam -> TP reduction -> mHC
// expand -> mHC pre -> RMSNorm -> dense MLP (strix_gemv) or router (Tier A) + MoE seam -> reduction -> mHC expand. Head:
// final collapse -> RMSNorm -> lm_head vocab slice (strix_gemv) -> local argmax -> argmax exchange. The default seams
// process one row at a time with the Tier A kernels (bitwise to src/glm/host) and strix_gemv (Tier B reference); the
// Optimized implementations replace them with fused / batched paths that must reproduce these bits.
// Weights: O_DIRECT reads through one pinned staging buffer (MiniMax DirectLoader pattern), rank slices per
// tools/glm/split_plan.py (H128-aligned EXL3 slices, plain tensors by rows).
#include "strix/glm/engine.hpp"
#include "strix/model_data/glm_5_3_flash.hpp"
#include "strix/pair/segmented_merge.hpp"
#include "strix/pair/argmax_status.hpp"
#include "strix/plan/rank_split.hpp"
#include "strix/hip_stream_readback.hpp"
#include "strix/exec/cohort_limits.hpp"
#include "strix/pair/tp_binding.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/serve/device_decode_readback.hpp"
#include <iostream>
#include "strix/session/prefill_session.hpp"
#include "strix/session/embed_splice_device.hpp"

#include "glm/engine/glm_fast_attn.hpp"
#include "glm/engine/glm_fast_moe.hpp"
#include "glm/engine/glm_rot_lut325_moe.hpp"
#include "glm/engine/glm_fast_i4_defaults.hpp"
#include "glm/engine/glm_fast_i4_pack.hpp"
#include "glm/engine/glm_sp4_attn.hpp"
#include "glm/engine/glm_mtp_trim.hpp"
#include "hip/core/hw_queue_probe.hpp"
#include "glm/load/glm_hybrid_rot_lut.hpp"
#include "strix/hip_hybrid_rot_lut_overlay.hpp"
#include "strix/weight/hybrid_rot_lut_agreement.hpp"
#include "strix/env_flags.hpp"
#include "strix/weight/lowbit_pack.hpp"
#include "core/host_free_memory.hpp"
#include "core/hip_bf16_embedding_rows.hpp"
#include "core/pointwise.hpp"
#include "strix/host_memory.hpp"
#include "strix/env_flags.hpp"
#include "strix/host_phase_timing.hpp"
#include "core/iu4.hpp"
#include "core/null_perturb.hpp"
#include "moe_core/int4_layer_policy.hpp"
#include "glm/prefill/glm_pf_aux.hpp"
#include "moe_core/route_tap_hip.hpp"
#include "glm/prefill/glm_pf_exact_moe.hpp"
#include "glm/prefill/glm_pf_wmma.hpp"
#include "glm/prefill/glm_pf_router_wmma.hpp"
#include "glm/engine/glm_lib.hpp"
#include "glm/engine/glm_embed_splice.hpp"
#include "glm/engine/glm_pack.hpp"
#include "glm/engine/glm_r1b.hpp"
#include "glm/engine/glm_kvshard.hpp"
#include "glm/prefill/glm_pf_capacity_policy.hpp"
#include "glm/engine/glm_kvshard_exchange.hpp"
#include "glm/kernels/glm_dsa.hpp"
#include "../kernels/glm_norm.hpp"
#include "glm/load/glm_model_description.hpp"
#include "glm/moe/glm_moe.hpp"
#include "glm/prefill/glm_pf_moe.hpp"
#include "glm/prefill/glm_prefill.hpp"
#include "strix/hc/hc_coeff_bank.hpp"
#include "glm/spec/glm_spec_dev.hpp"
#include "glm/xfer/glm_post_fast.hpp"
#include "glm/xfer/glm_xfer_exchange.hpp"
#include "glm/xfer/glm_post_exchange.hpp"
#include "strix/dist/communicator_hip.hpp"

#include <strix_trellis.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::glm::engine {

namespace D = strix::glm::dev;

// The explicit host adapter checks the description against the common model
// dimensions. Also bind the duplicated TP2 MoE and exchange constants here,
// without changing their kernel headers or their compiled launch schedules.
static_assert(moe::kHidden == kHidden && moe::kExperts == kExperts && moe::kTopE == kTopE && moe::kInter * 2 == kExpertI);
static_assert(pf::kMoeHidden == kHidden && pf::kMoeExperts == kExperts && pf::kMoeTop == kTopE && pf::kMoeInter * 2 == kExpertI);
static_assert(xfer::GlmSchedule::kLayers == kLayers && xfer::kRowF32 == std::size_t{kHidden} * sizeof(float));

namespace engine_detail {

using namespace detail;

struct Scratch {  // per-row scratch shared by the default seams (one row at a time)
    float *qkv, *f, *g, *b, *t128a, *t128b, *kda_scr, *beta, *o, *y1;
    float *qa, *qr, *q, *kva, *lat, *qI, *wh, *scores, *qt, *key, *gate;
    std::uint32_t *work, *tokens, *ntok;
    D::DsaSlot* slot_d;
    unsigned* t_d;
    float *eo, *ge, *ue, *ae, *sh;
    std::uint64_t cap;
};

// ---------------------------------------------------------------- layer weights
struct HcSite {
    float *fn = nullptr, *base = nullptr, *scale = nullptr;
    const std::uint16_t* fn16 = nullptr;  // resident FP16 image of fn (STRIX_GLM_PF_HC_BANK=1, bind_hc_bank) or null
};
struct LayerW {
    unsigned index = 0;
    bool kda = false, moe = false, mtp = false;
    HcSite hc_attn, hc_ffn;
    const std::uint16_t *in_norm = nullptr, *post_norm = nullptr;
    KdaLayerWeights kdaw;
    DsaLayerWeights dsaw;
    MoeLayerWeights moew;
    Mlp dense;
    KdaState kst;
    DsaState dst;
    // MTP only
    Linear eh_proj;
    const std::uint16_t *enorm = nullptr, *hnorm = nullptr, *head_norm = nullptr;
};

// Runs of one slot in a call's rows (rows of one slot are consecutive in a prefill call): f(first, count) per run.
template <class F>
void for_slot_runs(std::span<const Row> rows, F&& f) {
    for (unsigned r0 = 0; r0 < rows.size();) {
        unsigned n = 1;
        while (r0 + n < rows.size() && rows[r0 + n].slot == rows[r0].slot) ++n;
        f(r0, n);
        r0 += n;
    }
}
using Clock = std::chrono::steady_clock;

inline const std::string kP = "model.language_model.";

}  // namespace engine_detail

using namespace detail;
using engine_detail::Clock;
using engine_detail::HcSite;
using engine_detail::LayerW;
using engine_detail::Scratch;
using engine_detail::for_slot_runs;
using engine_detail::kP;

struct Engine::Impl {
    // Declared first = destroyed last: the memory watchdog keeps running through the HIP teardown of a failed load.
    mem::Probe probe;
    std::unique_ptr<mem::Monitor> monitor;
    Options opt;
    const pair::TpBinding resident;
    dist::Communicator* comm;
    PackReader pack;
    Lib lib;
    std::shared_ptr<Scratch> scr = std::make_shared<Scratch>();
    std::shared_ptr<AttnPath> attn;
    std::shared_ptr<MoePath> moe;
    std::shared_ptr<Exchange> xch;          // active for the entire forward, including its head / merge
    std::shared_ptr<Exchange> fallback_xch; // installed seam (CommExchange unless explicitly overridden)
    std::shared_ptr<Exchange> decode_xch;   // borrowed transport for decode, verify, and MTP
    std::shared_ptr<PrefillPath> pf;
    bool pf_seqpar = false;  // ordinary decode/verify never use it
    // Set only inside prefill_mtp_group's second forward: rows a solo prefill runs as legacy pieces (odd tails, 1-row
    // prompts) keep the legacy path even when their summed rows are even.
    bool pf_force_legacy = false;
    unsigned pf_streams = 2;  // single-stream experiment is explicit until device qualification
    bool pf_seqpar_auto_eligible = false;
    std::unique_ptr<xfer::SeqparExchange> seqpar_xch;
    struct InstallRefused : std::runtime_error { using std::runtime_error::runtime_error; };
    unsigned capacity_skip = 0, capacity_candidate = 0;
    bool loaded = false;        // load() finished
    bool pf_installed = false;  // pf came from Engine::set_prefill (not the default reference path)
    std::vector<LayerW> layers;
    std::uint16_t* embed = nullptr;
    // Owned device allocation freed with the engine (SP4 image, mHC coefficient bank).
    // STRIX_GLM_DECODE_SP4 (glm_sp4_attn.hpp): the SP4 image of this rank's attention slices (decode rows of the fast seam
    // read it; every Linear::sp4 points into it), placed after the load, beside the trellis image.
    struct DeviceArena {
        void* ptr = nullptr;
        DeviceArena() = default;
        DeviceArena(const DeviceArena&) = delete;
        DeviceArena& operator=(const DeviceArena&) = delete;
        ~DeviceArena() { if (ptr != nullptr) (void)hipFree(ptr); }
    } sp4_arena;
    bool sp4_attn_on = false;
    // STRIX_GLM_PF_HC_BANK=1 (strix/hc/hc_coeff_bank.hpp): FP16 images of every mHC site's fn, narrowed once after the
    // load for the explicit prompt mHC WMMA projection; HcSite::fn16 points into it. The FP32 fn stay as loaded.
    DeviceArena hc_bank_arena;
    strix::hc::coeff_bank::Index hc_bank;
    // Provided embedding rows (Engine::set_embed_rows): the splice of the next prefill call, the part inside the chunk
    // in progress and the device staging of one chunk's rows (sized in set_embed_rows, never during a prefill).
    strix::session::EmbedSplice embed_next, embed_chunk;
    std::uint16_t* embed_stage = nullptr;
    std::size_t embed_stage_rows = 0;
    const std::uint16_t* final_norm = nullptr;
    Linear head;
    std::uint32_t vocab0 = 0, vocab_n = 0;
    unsigned kda_heads = 0, mla_heads = 0, expert_i = 0, dense_i = 0;
    // activations
    float* hz = nullptr;                // [rows][24] mHC chains of a prefill chunk (pf::hc_pre_rows)
    float* hrr = nullptr;               // [rows] next-site norm factors of a prefill chunk (STRIX_GLM_PF_HC_FUSE)
    std::vector<unsigned char> no_mtp;  // per slot: chunk-prefilled, MTP cache not filled
    int null_layer = -1;  // set_null_flip (test hook)
    std::uint64_t null_pos = 0;
    unsigned null_elem = 0;
    float *X = nullptr, *X2 = nullptr, *F = nullptr, *mix = nullptr, *xc = nullptr, *xn = nullptr, *part = nullptr;
    float *logits = nullptr, *rlog = nullptr, *wts = nullptr, *hfin = nullptr, *hidden = nullptr, *amv = nullptr;
    std::uint32_t* rflags = nullptr;  // guard flags of the FAST prefill router (glm-pf-router-wmma-v1), RW rows, zero
    float *dg = nullptr, *du = nullptr, *da = nullptr;
    bool chain_winner = strix::envcfg::strict_flag("STRIX_GLM_CHAIN_WINNER", false);
    // One-use cache for a single consecutive greedy row. Never a source of
    // authority for token choice, which still belongs to the caller.
    std::uint32_t chained_token = kVocab, chained_slot = 0;
    std::uint64_t chained_pos = 0;
    std::uint32_t *chained_buffer = nullptr;
    std::uint32_t *ids = nullptr, *tok_d = nullptr, *ami = nullptr, *slot_d = nullptr;
    std::uint64_t* pos_d = nullptr;
    // ---- Prefill units (serving: a long prompt under load paused at layer boundaries, Options::prefill_units)
    // The row buffers a forward writes, as one set. While a piece is paused the engine's members point at the decode
    // window (rows [unit_rows, unit_rows + 8) of the same buffers) and the piece's own set waits in `units.saved`.
    struct RowSet {
        float *X, *X2, *F, *hz, *hrr, *mix, *xc, *xn, *part, *hfin, *hidden, *rlog, *wts;
        std::uint32_t *ids, *tok_d, *slot_d;
        std::uint64_t* pos_d;
    };
    std::size_t unit_rows = 0;               // RC: the prefill rows of every row buffer (the window starts here)
    std::array<bool, 2> seqpar_normed{};     // seqpar fused-norm carry between the layer ranges of one piece
    struct PrefillScoreDump {
        std::size_t first = 0, block = 1;
        std::string path;
        std::vector<float> logits;
    };
    struct UnitSession {
        bool active = false, paused = false;
        std::uint32_t slot = 0;
        std::uint64_t pos0 = 0;
        std::vector<std::uint32_t> tokens;
        std::uint32_t done = 0, total = 0;   // layer units of the whole prompt
        unsigned layer = 0;                  // next layer of the current piece (0: the piece has not started)
        std::size_t c0 = 0;                  // first prompt row of the current piece
        std::vector<Row> rows;               // the current piece
        strix::session::EmbedSplice embeds;  // provided rows of the whole run (Engine::set_embed_rows); owns the host rows
        unsigned last = 0, interior_flag = 0;
        RowSet saved{};
        PrefillScoreDump scores;
    } units;
    unsigned* flag = nullptr;
    hipStream_t stream = nullptr;
    static constexpr unsigned decode_rows = 8U;
    struct HeadGraphBinding {
        const float* residual;
        float* final;
        float* input;
        unsigned* flags;
        unsigned rows;
        unsigned flag_stride;
        std::uint64_t workspace;
        bool operator==(const HeadGraphBinding&) const = default;
    };
    ::strix::serve::ForwardGraphs<HeadGraphBinding, 4U * decode_rows> head_graphs;
    // Layer and pair graphs address both the linear workspace and the attention seam's scratch: either changing
    // (both are monotone counters, so the sum never repeats) retires every graph recorded against the old address.
    [[nodiscard]] std::uint64_t forward_workspace_generation() const noexcept {
        return lib.workspace_generation() + (attn ? attn->graph_generation() : 0U) + (moe ? moe->workspace_generation() : 0U);
    }
    struct LayerGraphBinding {
        const float* residual;
        const float* norm;
        std::uint64_t workspace;
        unsigned rows;
        bool r1b, verify, producer_publish;
        bool operator==(const LayerGraphBinding&) const = default;
    };
    ::strix::serve::ForwardGraphs<LayerGraphBinding, 4U * decode_rows> layer_graphs{2U * kLayers};
    struct PairGraphBinding {
        struct Shape {
            std::uint64_t workspace;
            unsigned width, ring_phase;
            bool verify, r1b, producer, split, fold;
            bool operator==(const Shape&) const = default;
        };
        Shape shape;
        unsigned tiles = 0;
        ::strix::serve::SpecLayoutKey<exec::kCohortTableMaxRows> layout{};
        std::array<AttnPath::PairGraphShape, exec::kCohortTableMaxRows> attention{};

        bool operator==(const PairGraphBinding& other) const {
            return shape == other.shape && layout == other.layout && tiles == other.tiles &&
                   std::equal(attention.data(), attention.data() + tiles, other.attention.data());
        }
    };
    using PairGraphRound = ::strix::serve::PairForwardRound<xfer::XferExchange::ForwardReplay>;
    ::strix::serve::PairVerifyIo<Exchange::MergeCtl, exec::kCohortTableMaxRows> pair_verify;
    ::strix::serve::PairForwardGraph<PairGraphBinding, PairGraphRound, 16> pair_graphs;
    bool pair_moe_warm = false;
    const ::strix::serve::DecodeGraphStats decode_graph_stats{model_data::glm_5_3_flash::name, opt.rank};
    using IdReply = std::array<std::uint32_t, decode_rows>;
    struct DecodeInputs {
        IdReply tokens, slots;
        std::array<std::uint64_t, decode_rows> positions;
    };
    std::optional<exec::HipRunAhead> run_ahead;
    std::optional<exec::HipPinnedObject<DecodeInputs>> run_ahead_inputs;
    const bool run_ahead_requested = dist::hip_run_ahead_enabled();
    bool native_step_paths = true;
    std::optional<device::HipStreamReadback<IdReply>> id_reply;
    ::strix::serve::DeviceDecodeReadback decode_readback;
    ::strix::serve::DeviceDecodeReadback mtp_readback;
    bool mtp_pinned_reply = false;
    ::strix::serve::DecodeOverlap* decode_overlap = nullptr;
    Profile prof;
    bool profiling = false;
    // profiling: events at segment boundaries; seg_cat[i] = category of the segment ending at event i
    // Profile segment categories. NOT k-prefixed: an enumerator named kHc here shadowed strix::glm::kHc (= 4) inside Impl
    // as 1, so X / X2 / F were sized for 2 rows (R >= 3 memory fault (review finding)) and gate_residual copied stream 0 only.
    enum Cat : int { segStart = -1, segEmbed, segHc, segKda, segDsa, segXch, segMoe, segDense, segHead };
    static_assert(kHc == 4 && kHidden == 4096, "a member name shadows glm::kHc / kHidden inside Impl (R >= 3 fault 7a5a9381)");
    std::vector<hipEvent_t> seg_ev;
    std::vector<int> seg_cat;
    std::size_t seg_n = 0;
    void mark(int cat) {
        if (!profiling) return;
        if (seg_n == seg_ev.size()) {
            hipEvent_t e{};
            hip_ok(hipEventCreate(&e), "profile event");
            seg_ev.push_back(e);
            seg_cat.push_back(cat);
        }
        seg_cat[seg_n] = cat;
        hip_ok(hipEventRecord(seg_ev[seg_n++], stream), "profile record");
    }
    void collect() {  // after the call's stream sync
        if (!profiling) return;
        hip_ok(hipEventSynchronize(seg_ev[seg_n - 1]), "profile sync");
        for (std::size_t i = 1; i < seg_n; ++i) {
            float ms = 0;
            hip_ok(hipEventElapsedTime(&ms, seg_ev[i - 1], seg_ev[i]), "profile elapsed");
            double* f[] = {&prof.embed, &prof.hc, &prof.kda, &prof.dsa, &prof.exchange, &prof.moe, &prof.dense, &prof.head};
            if (seg_cat[i] >= 0) *f[seg_cat[i]] += ms;
        }
        prof.attn = prof.kda + prof.dsa;
        prof.ffn = prof.moe + prof.dense;
        seg_n = 0;
    }
    bool smoke_head = false;
    // STRIX_GLM_STEP_FLAG=0: a plain step syncs for the layers' checkpoints before the head (old path).
    const bool defer_layer_flag = !(::strix::envcfg::lookup_unrecorded("STRIX_GLM_STEP_FLAG") != nullptr && std::string(::strix::envcfg::lookup_unrecorded("STRIX_GLM_STEP_FLAG")) == "0");
    const bool boundary_fused = !(::strix::envcfg::lookup_unrecorded("STRIX_GLM_BOUNDARY") != nullptr && std::string(::strix::envcfg::lookup_unrecorded("STRIX_GLM_BOUNDARY")) == "0");
    // STRIX_GLM_XB_PUBLISH (default on, =0 disables): the decode producers of an exchanged partial (attention o
    // projection, MoE down) write it into the exchange TX slot and publish it themselves: no copy + publish launch, and
    // the exchange starts at the end of the producer. Same bits. Needs the fused boundary (STRIX_GLM_BOUNDARY).
    const bool xb_publish_env = !(::strix::envcfg::lookup_unrecorded("STRIX_GLM_XB_PUBLISH") != nullptr && std::string(::strix::envcfg::lookup_unrecorded("STRIX_GLM_XB_PUBLISH")) == "0");
    bool xb_publish_on() const;
    std::uint64_t xb_publish_count = 0;
    // Split-producer chunk frames (Options::split_frame_*, resolved once by apps/glm_rank_defaults.hpp): a decode step of R rows
    // exchanges attn_sum / ffn_sum as head (columns [0, 2048)) + tail parts when the policy says so for R. Both ranks run the
    // same R, so the decision is identical on both. The head width is the half of the 4096 columns (16 Tier B blocks / 8 down groups).
    static constexpr unsigned kSplitHead = kHidden / 2;
    int split_override = -1;  // Engine::set_split_frame (benches): -1 resolved policy, 0 off, 1 on (R >= 2 only: no 1-row split down form)
    [[nodiscard]] xport::SplitFramePolicy split_policy() const {
        if (split_override >= 0) return {split_override == 1 ? xport::SplitFramePolicy::Mode::on : xport::SplitFramePolicy::Mode::off, 0};
        return {static_cast<xport::SplitFramePolicy::Mode>(opt.split_frame_mode), opt.split_frame_crossover};
    }
    struct SplitMid {
        Exchange* x;
        unsigned rows, cols;
    };
    static void split_mid(void* p) {
        const auto* m = static_cast<const SplitMid*>(p);
        m->x->split_head(m->rows, m->cols);
    }
    // MoE kernels (TP2 rank slices, I = 1024): default for world 2; STRIX_GLM_MOE=ref = DefaultMoe.
    const bool moe_fast = opt.world == 2 && !(::strix::envcfg::lookup_unrecorded("STRIX_GLM_MOE") != nullptr && std::string(::strix::envcfg::lookup_unrecorded("STRIX_GLM_MOE")) == "ref");
    // STRIX_GLM_MODEL_FORMAT=exl3 (default) | fast_i4. fast_i4 (lossy FAST identity glm-fast-i4): at load the routed
    // experts of the INT4 layers are decoded from EXL3 and converted on the GPU to the IU4 g64 pack (or read from a
    // matching STRIX_GLM_FAST_I4_PACK), and their EXL3 trellis is freed; prefill runs them W4A4 on the grouped IU4 core,
    // decode / MTP verify W4A16. Shared experts, attention, dense layers and the head stay EXL3. Exact identities are refused.
    const bool model_fast_i4 = [] {
        const char* v = ::strix::envcfg::lookup_unrecorded("STRIX_GLM_MODEL_FORMAT");
        if (v == nullptr || *v == '\0' || std::string(v) == "exl3") return false;
        if (std::string(v) == "fast_i4") return true;
        throw std::invalid_argument("STRIX_GLM_MODEL_FORMAT must be exl3 or fast_i4");
    }();
    // Layer / scope policy (src/moe_core/int4_layer_policy.hpp; the engine only names the options and the defaults).
    // STRIX_GLM_FAST_I4_EXL3_LAYERS = none | comma list of trunk MoE ordinals / ranges a-b (0 = the first MoE layer) that
    // keep the EXL3 routed experts in prefill and decode. Default 0-24 (glm_fast_i4_defaults.hpp): an early INT4 layer
    // costs a saturating KL step (about 0.007 alone), late layers about 0.0005 each; under FAST gate v2 ordinals >= 15
    // fail two windows, ordinals >= 25 pass every window FAST alone passes.
    // STRIX_GLM_FAST_I4_SCOPE = gate_up (default: the routed down stays EXL3, the largest error source) | all.
    // STRIX_GLM_FAST_I4_SCALE = fast_full (default: core/iu4.hpp fast full-range rule) | legacy (max|w| / 7).
    const strix::moe_core::Int4LayerPolicy i4_policy = [] {
        strix::moe_core::Int4LayerPolicy policy;
        const char* layers_env = ::strix::envcfg::lookup_unrecorded("STRIX_GLM_FAST_I4_EXL3_LAYERS");
        policy.source_mask = strix::moe_core::parse_int4_source_layers(layers_env == nullptr || *layers_env == '\0' ? fast_i4::kExl3LayersDefault : layers_env, "STRIX_GLM_FAST_I4_EXL3_LAYERS");
        const char* scope_env = ::strix::envcfg::lookup_unrecorded("STRIX_GLM_FAST_I4_SCOPE");
        policy.matrices = strix::moe_core::parse_int4_scope(scope_env == nullptr || *scope_env == '\0' ? fast_i4::kScopeDefault : scope_env, "STRIX_GLM_FAST_I4_SCOPE");
        return policy;
    }();
    const unsigned i4_matrices = i4_policy.matrices;
    const int i4_scale_rule = [] {
        const char* v = ::strix::envcfg::lookup_unrecorded("STRIX_GLM_FAST_I4_SCALE");
        if (v == nullptr || *v == '\0' || std::string(v) == "fast_full") return strix::core::iu4_scale_rule_fast_full;
        if (std::string(v) == "legacy") return strix::core::iu4_scale_rule_legacy;
        throw std::invalid_argument("STRIX_GLM_FAST_I4_SCALE must be fast_full or legacy");
    }();
    // INT4 layer: a trunk MoE layer whose ordinal the policy does not keep in EXL3 (the MTP layer stays EXL3).
    bool i4_layer_at(unsigned layer) const {
        if (!model_fast_i4 || layer == kMtpLayer || !is_moe_layer(layer)) return false;
        unsigned ordinal = 0;
        for (unsigned l = 0; l < layer; ++l) ordinal += l != kMtpLayer && is_moe_layer(l) ? 1U : 0U;
        return i4_policy.int4(ordinal);
    }
    fast_i4::Pack i4pack;
    double i4_convert_s = 0;
    std::uint64_t i4_bytes = 0;
    unsigned i4_layers = 0, i4_converted = 0;
    // attention fused Tier B (src/glm/attn/glm_attn_tierb, bits of strix_gemv): the FastAttn seam reads raw attention EXL3
    // linears (file layout, no strix_weights). STRIX_GLM_ATTN=ref or STRIX_GLM_TIERB=lib load them prepared and keep the
    // library calls (same bits). The MTP layer keeps prepared linears (its drafter callbacks use the library).
    // attention fused groups are built for the TP2 rank shapes (32 KDA heads / rank): world 1 keeps strix_gemv (same bits).
    const bool attn_tierb = opt.world == 2 && !(::strix::envcfg::lookup_unrecorded("STRIX_GLM_ATTN") != nullptr && std::string(::strix::envcfg::lookup_unrecorded("STRIX_GLM_ATTN")) == "ref") &&
                            !(::strix::envcfg::lookup_unrecorded("STRIX_GLM_TIERB") != nullptr && std::string(::strix::envcfg::lookup_unrecorded("STRIX_GLM_TIERB")) == "lib");
    const bool post_ref = ::strix::envcfg::lookup_unrecorded("STRIX_GLM_POST") != nullptr && std::string(::strix::envcfg::lookup_unrecorded("STRIX_GLM_POST")) == "ref";
    // hc_pre_v3 variant: default 7 (qualified revision a7c9d6db, bitwise rows 1-8); STRIX_GLM_HC_PRE_V=4 keeps the previous one.
    const int hc_pre_variant = ::strix::envcfg::lookup_unrecorded("STRIX_GLM_HC_PRE_V") != nullptr ? std::atoi(::strix::envcfg::lookup_unrecorded("STRIX_GLM_HC_PRE_V")) : 7;
    IdentityMode identity = opt.identity;
    // Frozen when load starts for identical load-plan and actual-load allocations.
    IdentityMode load_identity = opt.identity;
    bool r1b = false;
    // route log (identity comparisons): ids [kLayers][8] of row 0 of the last forward, device; off by default.
    bool route_log = false;
    unsigned cur_layer = 0;
    std::unique_ptr<KvShard> kv_shard;
    bool kv_shard_auto = false;
    std::uint32_t* route_log_d = nullptr;
    bool load_test = false;
    // speculative verify (Options::spec): per-row / replay flags, per-slot pending rows + current replay set
    unsigned *row_flag = nullptr, *replay_flag = nullptr;
    std::vector<unsigned> pending, cur;
    // MTP drafter buffers (Options::mtp): own flag (drafter non-finite never touches the trunk flag), h' rows
    unsigned* mtp_flag = nullptr;
    float* trunk_logits = nullptr;
    std::vector<Row> mtp_rows;
    std::vector<std::uint32_t> mtp_slots;
    std::vector<std::uint64_t> mtp_positions;
    float *m_e = nullptr, *m_en = nullptr, *m_hn = nullptr, *m_cat = nullptr, *m_z = nullptr, *m_r = nullptr, *m_y = nullptr, *m_h = nullptr, *m_hs = nullptr,
          *m_mz = nullptr;
    // load memory accounting (design notes): plan (dry run) -> calibration -> admission -> checked load
    mem::LoadPlan plan;
    mem::AllocModel amodel;
    mem::Margins margins;
    mem::Snapshot base;

    Impl(Options o, dist::Communicator* c, const pair::TpBinding* stage = nullptr);

    void bind_shard_exchange();

    // Never share transport progress between implementations. complete() joins Xfer jobs and seals any deferred
    // CRC; the stream sync also retires device consumers of either implementation's receive buffers / flags.
    void switch_exchange(const std::shared_ptr<Exchange>& next) {
        if (xch == next) return;
        xch->complete(stream);
        hip_ok(hipStreamSynchronize(stream), "exchange switch sync");
        if (comm && comm->device_exchange() && xch == fallback_xch) comm->release_transport(stream);
        xch = next;
    }

    enum class ForwardKind { Plain, Verify, Mtp, Gate, Prefill };
    void select_exchange(ForwardKind kind, unsigned rows, bool pair_target = false) {
        const char* env = ::strix::envcfg::lookup_unrecorded("STRIX_GLM_SPEC_XCH");
        const std::string mode = env == nullptr || *env == '\0' ? "xfer" : env;
        if (mode != "xfer" && mode != "comm") throw std::invalid_argument("STRIX_GLM_SPEC_XCH must be xfer or comm");
        const bool fast = kind == ForwardKind::Plain ||
                          ((kind == ForwardKind::Verify || kind == ForwardKind::Mtp) && mode == "xfer");
        const auto capacity = pair_target ? opt.step_rows : decode_rows;
        switch_exchange(decode_xch && fast && rows > 0 && rows <= capacity ? decode_xch : fallback_xch);
    }

    std::string L(unsigned l) const { return kP + "layers." + std::to_string(l) + "."; }

    void load_hc(LayerW& w, unsigned l);
    void bind_sp4_decode();
    // STRIX_HYBRID_ROT_LUT_PACK (strix/weight/hybrid_rot_lut_overlay.hpp, glm/load/glm_hybrid_rot_lut.hpp): this rank's
    // vocabulary slice of a rot-lut head in place of the trellis head (released when the pack head serves every pass;
    // kept for a drafter-labelled head). Off (the default): hybrid_head is empty and run_head is the trellis head call,
    // unchanged. The routed experts are never in the overlay.
    ::strix::hip_rot_lut::HybridDevice hybrid;
    ::strix::hip_rot_lut::HybridDevice::HeadWindow hybrid_head{};
    std::string hybrid_head_id = "none";
    void bind_hybrid_rot_lut();
    // The effective outcome both ranks agreed on (hybrid_rot_lut_agreement.hpp identity_text), "" when the request is off:
    // published to the receipts, the pair hello and the prefix identity through Engine::hybrid_identity().
    std::string hybrid_identity;
    // Device bytes of the overlay head staged beside the trellis head (0: no overlay head to stage); the ledger's swap peak.
    std::uint64_t hybrid_swap_peak_bytes() const;
    [[nodiscard]] std::string hybrid_routed_identity() const;
    // STRIX_HYBRID_ROT_LUT_ROUTED=rot-lut325 (glm/load/glm_hybrid_rot_lut.hpp): the MoE layers whose 288 x 3 routed
    // matrices the pack codes as rot-lut325 entries. Decided before the memory plan (open_routed_rot_lut325, host only),
    // so the plan and the load both skip those layers' EXL3 routed slices and allocate one bank per layer instead
    // (load_routed_rot_lut325). Off (the default): nothing here is read and every layer loads as before.
    struct Routed325 {
        ::strix::weight::hybrid_rot_lut::Overlay overlay;
        glm::hybrid_rot_lut::RoutedPlan plan;
        glm::hybrid_rot_lut::RoutedGeometry geometry;
        ::strix::weight::hybrid_rot_lut::Residency residency;
        std::uint32_t tag = 0;  // layers and pack, folded into the rank policy handshake (0: no layer replaced)
        unsigned loaded = 0;
        double seconds = 0.0;
    } routed325;
    void open_routed_rot_lut325();
    void load_routed_rot_lut325(LayerW& w, const std::string& m);
    void report_routed_rot_lut325();
    // A layer on a rot-lut325 bank has no EXL3 routed image for a prefill path's own MoE: its chunk rows take the
    // engine's MoE seam in grouped wide tiles (up to kRotLutPrefillRows rows per call: one shared-expert GEMM and
    // expert-major grouped WMMA routed walks instead of B=8 ungrouped Chunk=1 slices).
    static constexpr unsigned kRotLutPrefillRows = 512U;
    bool moe_rows_by_seam(const LayerW& w) const { return w.moew.r325.on() || pf->moe_by_row(); }
    unsigned moe_seam_block(const LayerW& w) const {
        return w.moew.r325.on() ? kRotLutPrefillRows : std::clamp(pf->moe_row_block(), 1U, 8U);
    }
    // Head of `count` final-normed rows: [count][kHidden] FP32 -> out [count][vocab_n].
    void run_head(const float* in, float* out, unsigned count, hipStream_t s,
                  ::strix::weight::hybrid_rot_lut::Pass pass = ::strix::weight::hybrid_rot_lut::Pass::decode) {
        if (hybrid_head && hybrid.launch(hybrid_head.view, hybrid_head.role, pass, in, count, out, s)) return;
        if (head.prepared == nullptr) {  // released for an overlay head that serves every non-empty pass
            if (count == 0U) return;
            throw std::logic_error("glm head: the trellis head was released for an overlay head that serves every pass");
        }
        lib.run(head, in, out, count, s);
    }
    void bind_hc_bank();
    glm::pf::HcProjection hc_projection(const HcSite& site) const { return glm::pf::HcProjection(opt.prefill_hc_wmma, site.fn16); }
    void load_dsa(LayerW& w, const std::string& a);
    const std::uint16_t* pack_r1b(const std::uint16_t* w, unsigned n);
    void load_moe(LayerW& w, const std::string& m);
    void install_i4(LayerW& w, bool hit, bool prefill_only = false);
    // Layer receipt (xphalf-anomaly rule): the first converted MoE layer's decode MoE block (routed + shared + R16) on
    // R = 4 deterministic rows (unit-RMS pseudo-random hidden states, 8 distinct experts per row, weights 1/8 * 2.5)
    // with the EXL3 routed weights (still in the layer buffer) and with the fast_i4 pack: rel-L2 of the outputs. A
    // conversion / layout bug shows as rel-L2 ~1; the expected INT4 error is a few 1e-2.
    template <class Convert> void i4_receipt(const LayerW& w, const std::vector<moe::ExpertSlices>& host, Convert&& convert) {
        constexpr unsigned R = 4;
        std::vector<float> x(std::size_t{R} * kHidden), rwt(std::size_t{R} * kTopE, 2.5F / kTopE), y0(x.size()), y1(x.size());
        std::vector<std::uint32_t> rid(std::size_t{R} * kTopE);
        std::uint64_t st = 0x9e3779b97f4a7c15ULL;
        for (auto& v : x) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            v = (static_cast<float>(static_cast<std::uint32_t>(st >> 40)) / 16777216.0F - 0.5F) * 3.4641F;  // uniform, unit RMS
        }
        for (unsigned r = 0; r < R; ++r)
            for (unsigned k = 0; k < kTopE; ++k) rid[r * kTopE + k] = (r * 7U + k * 36U) % kExperts;  // distinct, ascending per row
        float *dx = nullptr, *dw = nullptr, *dy = nullptr;
        std::uint32_t* di = nullptr;
        moe::ExpertSlices* dt = nullptr;
        void* ws = nullptr;
        hip_ok(hipMalloc(&dx, x.size() * 4), "receipt");
        hip_ok(hipMalloc(&dw, rwt.size() * 4), "receipt");
        hip_ok(hipMalloc(&dy, x.size() * 4), "receipt");
        hip_ok(hipMalloc(&di, rid.size() * 4), "receipt");
        hip_ok(hipMalloc(&dt, host.size() * sizeof(moe::ExpertSlices)), "receipt");
        hip_ok(hipMalloc(&ws, moe::moe_workspace_bytes()), "receipt");
        hip_ok(hipMemset(ws, 0, moe::moe_workspace_bytes()), "receipt");
        hip_ok(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice), "receipt");
        hip_ok(hipMemcpy(dw, rwt.data(), rwt.size() * 4, hipMemcpyHostToDevice), "receipt");
        hip_ok(hipMemcpy(di, rid.data(), rid.size() * 4, hipMemcpyHostToDevice), "receipt");
        hip_ok(hipMemcpy(dt, host.data(), host.size() * sizeof(moe::ExpertSlices), hipMemcpyHostToDevice), "receipt");
        auto ex = [](const Linear& l) { return moe::Exl3{l.raw.trellis, l.raw.suh, l.raw.svh, l.raw.input, l.raw.output, l.raw.bits}; };
        moe::MoeView v;
        v.rows = R;
        v.y = dx;
        v.ids = di;
        v.weights = dw;
        v.experts = dt;
        v.shared = {ex(w.moew.shared.gate), ex(w.moew.shared.up), ex(w.moew.shared.down)};
        v.out = dy;
        v.ws.base = ws;
        moe::enqueue_experts(v, stream);  // EXL3 reference before load-time conversion
        hip_ok(hipStreamSynchronize(stream), "receipt");  // the engine stream is non-blocking: no implicit order with hipMemcpy
        hip_ok(hipMemcpy(y0.data(), dy, y0.size() * 4, hipMemcpyDeviceToHost), "receipt");
        convert();
        for (unsigned m = 0; m < i4_matrices; ++m) {
            v.i4.wq[m] = w.moew.i4.wq[m];
            v.i4.ws[m] = w.moew.i4.ws[m];
        }
        moe::enqueue_experts(v, stream);
        hip_ok(hipStreamSynchronize(stream), "receipt");
        hip_ok(hipMemcpy(y1.data(), dy, y1.size() * 4, hipMemcpyDeviceToHost), "receipt");
        double num = 0, den = 0;
        for (std::size_t i = 0; i < y0.size(); ++i) {
            num += (static_cast<double>(y1[i]) - y0[i]) * (static_cast<double>(y1[i]) - y0[i]);
            den += static_cast<double>(y0[i]) * y0[i];
        }
        for (void* p : {static_cast<void*>(dx), static_cast<void*>(dw), static_cast<void*>(dy), static_cast<void*>(di), static_cast<void*>(dt), ws})
            (void)hipFree(p);
        std::printf("glm fast_i4 receipt: rank %u layer %u decode MoE block (R=%u synthetic rows, routed+shared) rel-L2 fast_i4 vs EXL3 %.4e "
                    "(|y| rms %.4e)\n", opt.rank, w.index, R, std::sqrt(num / std::max(den, 1e-30)), std::sqrt(den / static_cast<double>(y0.size())));
    }
    bool i4_pack_suh() const { return false; }
    void i4_pack_read(const I4Routed& q, unsigned layer, const std::vector<Mlp>& experts);
    void i4_pack_write(const I4Routed& q, unsigned layer, const std::vector<Mlp>& experts);
    void load_layer(unsigned l);

    // The load sequence, run twice: once as a dry run (lib.planning(): records every allocation, nothing read or
    // allocated) and once for real with a memory check after every step. `step` is called after each step.
    template <class Step> void load_steps(bool want_head, Step&& step) {
        if (resident.layer_begin == 0U) {
            embed = static_cast<std::uint16_t*>(lib.upload_rows(kP + "embed_tokens.weight"));
            if (lib.dtype(kP + "embed_tokens.weight") != "BF16") throw std::runtime_error("embedding must be BF16");
            step("embed");
        }
        if (resident.grouped) layers.resize(resident.layer_end);  // preserve global layer indexing
        for (unsigned l = resident.layer_begin; l < resident.layer_end; ++l) {
            load_layer(l);
            step("layer " + std::to_string(l));
        }
        if (opt.mtp) {
            load_layer(kMtpLayer);
            step("mtp");
        }
        if (want_head) {
            final_norm = static_cast<const std::uint16_t*>(lib.upload_rows(kP + "norm.weight"));
            head = lib.out_slice("lm_head", vocab0, vocab_n);
            step("head");
        }
    }

    void start_monitor();

    void calibrate();

    LoadReport load(const std::function<unsigned(const mem::LoadAdmission&)>& select_max_rows,
                    const std::function<void(const mem::LoadAdmission&)>& admit_prefill,
                    const std::function<std::shared_ptr<PrefillPath>(bool)>& make_prefill);

    LoadReport load_checked(const std::function<unsigned(const mem::LoadAdmission&)>& select_max_rows,
                            const std::function<void(const mem::LoadAdmission&)>& admit_prefill,
                    const std::function<std::shared_ptr<PrefillPath>(bool)>& make_prefill);

    // Headroom kept for allocations made after the load by their owners' first use (strix matmul workspace, HIP runtime);
    // STRIX_GLM_MEM_FWD_RESERVE_GIB (default 0.5). A prefill path admits its own buffers (make_prefill_path).
    static std::uint64_t fwd_reserve() {
        const char* e = ::strix::envcfg::lookup_unrecorded("STRIX_GLM_MEM_FWD_RESERVE_GIB");
        return e != nullptr && *e ? static_cast<std::uint64_t>(std::strtod(e, nullptr) * static_cast<double>(mem::kGiB)) : mem::kGiB / 2;
    }

    void check_step(const std::string& name, std::size_t i, Clock::time_point t0);

    // Everything a chunked prefill through `p` needs, allocated now so a prefill allocates no device memory: prepared
    // copies of raw-only shared experts (needs_prepared_shared), the MoE seam's per-layer tables (used per row when
    // moe_by_row, and by decode), and the LinearRunner workspace for the path's calls and every GEMV call. Each step
    // is admitted against hipMemGetInfo free and MemAvailable with the path's margin before it allocates.
    template<class Install>
    void vote_prefill_install(Install&& install, std::uint32_t tag) {
        struct Vote { std::uint32_t fits = 0, seqpar = 0; std::array<char, 768> reason{}; };
        std::array<Vote, 2> votes{};
        std::exception_ptr install_error;
        try {
            install();
            votes[0].fits = 1;
            std::snprintf(votes[0].reason.data(), votes[0].reason.size(), "installed");
        } catch (const std::runtime_error& e) {
            // Retry only an admission refusal. Compiler/runtime and model errors
            // are not evidence that a smaller layout is safe to execute.
            votes[0].fits = std::string(e.what()).find("refusing") != std::string::npos ? 0U : 2U;
            std::snprintf(votes[0].reason.data(), votes[0].reason.size(), "%s", e.what());
        } catch (...) {
            install_error = std::current_exception();
            votes[0].fits = 3;
            std::snprintf(votes[0].reason.data(), votes[0].reason.size(), "install failed");
        }
        votes[0].seqpar = pf_seqpar ? 1U : 0U;
        if (opt.world == 2 && comm && !load_test && !opt.external_exchange) {
            comm->exchange_host({reinterpret_cast<const std::byte*>(&votes[0]), sizeof(Vote)},
                                {reinterpret_cast<std::byte*>(&votes[1]), sizeof(Vote)},
                                {static_cast<std::uint32_t>(dist::TagKind::raw_slots), tag, capacity_candidate});
            if (votes[1].fits > 3U || votes[1].seqpar > 1U || votes[1].reason.back() != '\0')
                throw std::runtime_error("glm capacity: invalid install vote");
        } else votes[1] = votes[0];
        if (install_error) std::rethrow_exception(install_error);
        if (votes[1].fits == 3U) throw std::runtime_error("peer install failed");
        if (votes[0].fits == 1U && votes[1].fits == 1U && votes[0].seqpar != votes[1].seqpar)
            throw std::runtime_error("glm: rank policy mismatch (PF_SEQPAR install decision)");
        if (votes[0].fits == 1U && votes[1].fits == 1U) return;
        const std::string reason = std::string("glm capacity install: local: ") + votes[0].reason.data() +
            "; peer: " + votes[1].reason.data();
        std::fprintf(stderr, "%s; %s\n", reason.c_str(),
            votes[0].fits == 2U || votes[1].fits == 2U ? "fatal install error" : "trying next permitted layout");
        if (votes[0].fits == 2U || votes[1].fits == 2U) throw std::runtime_error(reason);
        throw InstallRefused(reason);
    }

    std::uint64_t prefill_install_bytes(bool prepared_shared) const;

    void install_prefill(PrefillPath& p);

    void warm_moe(MoePath& m, std::uint64_t margin);

    void alloc();

    void check_flag(const char* where);

    void check_flag_value(unsigned value, const char* where);

    void check_peer_finite(std::span<const std::uint32_t> peer_ids, const char* where);

    void read_decisions(std::span<std::uint32_t> out, const std::uint32_t* source, const char* operation, const char* fence);

    void hc_pre(const float* x, const float* fn, const float* hc_base, const float* scale, float* f, float* m, float* c, unsigned R);
    void router_route(const float* x, const MoeLayerWeights& w, unsigned R);
    void pf_router(const float* x, const MoeLayerWeights& w, float* log, unsigned rows, std::size_t row0, hipStream_t s);
    void router_route_impl(const float* x, const MoeLayerWeights& w, unsigned R, std::size_t row_offset = 0U);

    void boundary(unsigned* c1, unsigned c1_stride, unsigned R, bool pfc = false, const float* produced = nullptr);

    void layers_forward_pipeline(std::span<const Row> rows, unsigned n_layers);

    void layers_forward_seqpar(std::span<const Row> rows, unsigned n_layers, unsigned l0, unsigned l1);

    void splice_embed_rows(const strix::session::EmbedSplice& chunk, float* dst, unsigned copies, unsigned R, bool seqpar);

    void enqueue_mtp_concat(unsigned rows);
    void enqueue_mtp_confidence(const float* row_logits, unsigned window = 0U);
    void read_mtp_reply(std::span<float> value, std::span<std::uint32_t> id, std::span<unsigned> flags,
                        std::span<std::array<float, 2>> confidence);

    void enqueue_pair_verify(xfer::XferExchange& exchange, unsigned rows, const SpecRows& spec);

    bool bind_pair_forward_key(PairGraphBinding& key, unsigned phase, std::span<const Row> rows,
                               const SpecRows* spec);

    [[nodiscard]] ::strix::serve::ForwardGraphDiagnostics forward_diagnostics(bool route_supported) const;

    template <class Enqueue>
    bool try_pair_forward(xfer::XferExchange& exchange, std::span<const Row> rows, unsigned layers_count,
                          const SpecRows* spec, Enqueue&& enqueue);

    bool layers_forward(std::span<const Row> rows, unsigned n_layers, ForwardKind kind, const SpecRows* sp = nullptr,
                        unsigned l0 = 0, unsigned l1 = ~0U, DecodeInputs* pinned = nullptr, bool pair_head = false,
                        const Exchange::MergeCtl* verify_control = nullptr, bool grouped = false);

    void enqueue_layer_body(std::span<const Row> rows, unsigned n_layers, ForwardKind kind, const SpecRows* sp,
                            unsigned l0, unsigned l1, bool seqpar, bool exchange_selected);

    void enqueue_head(unsigned rows, unsigned* flags, unsigned flag_stride, bool draft = false);

    std::vector<std::uint32_t> step(std::span<const Row> rows, const pair::TpBinding* stage = nullptr, std::span<float> seam = {});

    // Per-layer residuals of row 0 (identity comparisons, one load): out[t][l][4][4096] after every layer l < n_layers.
    std::vector<float>* layer_dump = nullptr;
    std::vector<float> gate_residual_layers(std::span<const std::uint32_t> tokens, unsigned n_layers);
    std::vector<float> gate_residual(std::span<const std::uint32_t> tokens, unsigned n_layers);

    bool reference_prefill_installed() const;
    // Chunked prefill through the PrefillPath (prefill): chunks of max_rows rows; head on the last row only.
    unsigned score_calls_ = 0;  // prefill calls of this process (score dump file index)
    PrefillScoreDump prefill_score_dump(std::size_t rows, unsigned call) const;
    template<class Normalized>
    void score_prefill_piece(PrefillScoreDump& dump, std::size_t first, std::size_t rows, Normalized normalized) {
        const std::size_t end = first + rows;
        const std::size_t begin = std::max(first, dump.first);
        for (std::size_t pos = begin; pos < end; pos += dump.block) {
            const auto count = static_cast<unsigned>(std::min(dump.block, end - pos));
            run_head(normalized(pos - first, count), logits, count, stream, ::strix::weight::hybrid_rot_lut::Pass::prefill);
            hip_ok(hipMemcpyAsync(dump.logits.data() + (pos - dump.first) * vocab_n, logits,
                                  std::size_t{count} * vocab_n * sizeof(float), hipMemcpyDeviceToHost, stream),
                   "score logits");
        }
        if (begin < end) hip_ok(hipStreamSynchronize(stream), "score sync");
    }
    void write_prefill_scores(const PrefillScoreDump& dump, std::size_t rows, const char* source) const;
    const bool piece_log = strix::envcfg::flag("STRIX_GLM_PF_PIECE_LOG", false, strix::EnvFlagMatch::exact);
    std::uint32_t prefill_chunked(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0,
                                  const strix::session::EmbedSplice& embeds = {});

    // ---- Prefill units (Options::prefill_units; PFFIX spec (b)): prefill_mtp as a session that pauses at layer
    // boundaries of its current piece. Same pieces (max_rows), same kernels, same order per row as the whole call.
    // A piece is pausable when its forward takes a layer range: the seqpar schedule or the plain chunked loop (the
    // half-row pipeline without seqpar and the kvshard prefill run a piece whole).
    bool unit_pausable(unsigned R) const {
        if (pf_seqpar && xfer::seqpar_admits(R)) return true;
        return opt.pf_pipeline != 2 && !kv_shard;
    }
    bool prefill_units_admit(std::uint64_t rows) const {
        const strix::session::LayerUnits lu{rows, static_cast<std::uint32_t>(std::max<std::size_t>(1, opt.max_rows)), opt.layers, pf_seqpar};
        return opt.prefill_units && lu.all_pieces_pausable([this](std::uint32_t r) { return unit_pausable(r); });
    }
    RowSet row_set() const { return {X, X2, F, hz, hrr, mix, xc, xn, part, hfin, hidden, rlog, wts, ids, tok_d, slot_d, pos_d}; }
    void set_rows(const RowSet& s) {
        X = s.X, X2 = s.X2, F = s.F, hz = s.hz, hrr = s.hrr, mix = s.mix, xc = s.xc, xn = s.xn, part = s.part;
        hfin = s.hfin, hidden = s.hidden, rlog = s.rlog, wts = s.wts, ids = s.ids, tok_d = s.tok_d, slot_d = s.slot_d, pos_d = s.pos_d;
    }
    RowSet window_of(const RowSet& s) const {
        const std::size_t r = unit_rows;
        return {s.X + r * kHc * kHidden, s.X2 + r * kHc * kHidden, s.F + r * kHc * kHidden, s.hz + r * kHcMix, s.hrr + r,
                s.mix + r * kHcMix, s.xc + r * kHidden, s.xn + r * kHidden, s.part + r * kHidden, s.hfin + r * kHidden,
                s.hidden + r * kHidden, s.rlog + r * kExperts, s.wts + r * kTopE, s.ids + r * kTopE, s.tok_d + r,
                s.slot_d + r, s.pos_d + r};
    }
    void unit_pause();
    void unit_resume();
    void prefill_mtp_cancel();
    void prefill_mtp_begin(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t pos0);
    bool prefill_mtp_advance(std::uint32_t n, Exchange::MergeCtl& ctl, Engine::MtpPrefillOut& out, bool seed_needed = true);
    Engine::MtpPrefillOut prefill_mtp(std::uint32_t slot, std::span<const std::uint32_t> tokens,
                                     std::uint64_t pos0, Exchange::MergeCtl& ctl, bool seed_needed);

    bool prefill_mtp_group_supported() const {
        return opt.mtp && !layers.empty() && layers.back().mtp && opt.layers == kLayers && final_norm != nullptr &&
               pf != nullptr && pf->exact_linears() && !reference_prefill_installed() && opt.pf_pipeline == 1 &&
               !kv_shard && !load_test;
    }
    void final_hidden_rows(unsigned R, bool seqpar_forward);
    std::vector<Engine::MtpPrefillOut> prefill_mtp_group(std::span<const Engine::GroupPrompt> members, Exchange::MergeCtl& ctl);

    void reset(std::uint32_t slot);

    void mtp_cache(std::uint32_t slot, const float* h, std::span<const std::uint32_t> tokens,
                   std::uint64_t pos0, bool pfc, const strix::session::EmbedSplice* embeds = nullptr);

    void mtp_cache_rows(const float* h, std::span<const std::uint32_t> tokens, bool pfc,
                        const strix::session::EmbedSplice* embeds = nullptr, bool per_row_flags = false);
    void mtp_input_rows(const float* h, unsigned R, bool pfc, const strix::session::EmbedSplice* embeds, const CallCtx& c);
    ::strix::glm::mtp_trim::Plan mtp_prompt_cache(std::uint32_t slot, const float* h, std::span<const std::uint32_t> tokens,
                                                  std::uint64_t pos0, const strix::session::EmbedSplice* embeds);

    Engine::MtpOut mtp(std::uint32_t slot, const float* h, std::span<const std::uint32_t> tokens, std::uint64_t pos0,
                       Exchange::MergeCtl& ctl, bool bootstrap = false, unsigned inherited_flag = 0);

    std::vector<Engine::MtpOut> mtp_batch(std::span<const Engine::MtpWindow> windows,
                                         std::span<Exchange::MergeCtl> controls);

    Engine::VerifyOut verify(std::uint32_t slot, std::span<const std::uint32_t> tokens, std::uint64_t p, Exchange::MergeCtl& ctl);
    bool verify_multi_supported() const { return attn && attn->supports_multi_slot_verify(); }
    Engine::VerifyOut verify_multi(std::span<const Row> rows, Exchange::MergeCtl& ctl);
    Engine::VerifyOut verify_rows(std::span<const Row> rows, const SpecRows& sp, Exchange::MergeCtl& ctl);
    void commit(std::uint32_t slot, unsigned rows, std::uint64_t);
    void flush(std::uint32_t slot);

    // Device regions of one slot's snapshot, in serialization order (frontier caps the DSA prefix).
    template <typename F>
    void for_each_state_region(std::uint32_t slot, std::uint64_t frontier, F&& f,
                               strix::state::RawRows index_rows = strix::state::RawRows::full,
                               unsigned first_layer = 0, unsigned end_layer = ~0U) const {
        if (index_rows != strix::state::RawRows::full && kv_shard)
            throw std::invalid_argument("state layout: the DSA index tail form needs the unsharded DSA (a kv-sharded slot "
                                        "serializes its owned prefix, kvshard::owned_prefix)");
        const auto limit = std::min<std::size_t>(end_layer, layers.size());
        for (std::size_t layer = std::max(first_layer, resident.layer_begin); layer < limit; ++layer) {
            const LayerW& w = layers[layer];
            if (w.kda) {
                const std::size_t s = static_cast<std::size_t>(kda_heads) * kKdaDim * kKdaDim, c = 3ULL * kda_heads * kKdaDim * 3;
                f(w.kst.S + slot * s, s * 4);
                f(w.kst.conv + slot * c, c * 4);
            } else {
                const std::size_t cap = static_cast<std::size_t>(w.dst.shard ? kvshard::storage_tokens(w.dst.cap) : w.dst.cap);
                const auto global_n = std::min<std::uint64_t>(w.dst.cap, frontier);
                const std::size_t n = static_cast<std::size_t>(w.dst.shard ? kvshard::owned_prefix(global_n, opt.rank) : global_n);
                f(w.dst.latent + slot * cap * kKvLora, n * kKvLora * 2);
                // index key / gate: the window of the form (full: [0, n); open_tail: the open pool block only)
                const auto index = strix::glm::state_layout::index_rows(index_rows, n);
                f(w.dst.ikey + (slot * cap + index.first) * kIdxDim, index.rows * kIdxDim * 2);
                f(w.dst.igate + (slot * cap + index.first) * kIdxDim, index.rows * kIdxDim * 2);
                f(w.dst.pooled + slot * (cap / kKpool) * kIdxDim, (n / kKpool) * kIdxDim * 4);
            }
        }
    }

    std::size_t state_payload_bytes(std::uint32_t slot, std::uint64_t frontier,
                                    strix::state::RawRows index_rows = strix::state::RawRows::full,
                                    unsigned first_layer = 0, unsigned end_layer = ~0U) const {
        std::size_t total = 0;
        for_each_state_region(slot, frontier, [&](const void*, std::size_t bytes) { total += bytes; }, index_rows, first_layer, end_layer);
        return total;
    }

    // One sized buffer, copies queued on the engine stream (ordered after its pending work), one sync.
    std::vector<std::uint8_t> state_bytes(std::uint32_t slot, std::uint64_t frontier = ~std::uint64_t{0},
                                          unsigned first_layer = 0, unsigned end_layer = ~0U) {
        const std::size_t key_bytes = kv_shard ? sizeof(kvshard::SnapshotKey) : 0;
        const std::size_t payload = state_payload_bytes(slot, frontier, strix::state::RawRows::full, first_layer, end_layer);
        std::vector<std::uint8_t> out(key_bytes + payload);
        std::size_t o = key_bytes;
        for_each_state_region(slot, frontier, [&](const void* p, std::size_t bytes) {
            if (bytes) hip_ok(hipMemcpyAsync(out.data() + o, p, bytes, hipMemcpyDeviceToHost, stream), "state");
            o += bytes;
        }, strix::state::RawRows::full, first_layer, end_layer);
        hip_ok(hipStreamSynchronize(stream), "state sync");
        if (kv_shard) {
            const auto key = kvshard::snapshot_key(opt.capacity, opt.rank, std::min(opt.capacity, frontier), payload);
            std::memcpy(out.data(), key.data(), sizeof(key));
        }
        return out;
    }

    void restore_state(std::uint32_t slot, std::span<const std::uint8_t> in, std::uint64_t frontier,
                       strix::state::RawRows index_rows = strix::state::RawRows::full) {
        if (slot >= opt.slots) throw std::out_of_range("restore_state: slot");
        const std::size_t key_bytes = kv_shard ? sizeof(kvshard::SnapshotKey) : 0;
        const std::size_t payload = state_payload_bytes(slot, frontier, index_rows);
        if (kv_shard)
            kvshard::validate_snapshot(in.data(), in.size(), true,
                                       kvshard::snapshot_key(opt.capacity, opt.rank, std::min(opt.capacity, frontier), payload));
        else kvshard::validate_snapshot(in.data(), in.size(), false);
        if (in.size() < key_bytes + payload) throw std::invalid_argument("restore_state: state shorter than this engine's layout");
        if (in.size() > key_bytes + payload) throw std::invalid_argument("restore_state: state longer than this engine's layout");
        reset(slot);  // memsets on the stream; the copies below are queued after them (index tail: the holes keep them)
        std::size_t o = key_bytes;
        for_each_state_region(slot, frontier, [&](const void* p, std::size_t bytes) {
            if (bytes) hip_ok(hipMemcpyAsync(const_cast<void*>(p), in.data() + o, bytes, hipMemcpyHostToDevice, stream), "restore");
            o += bytes;
        }, index_rows);
        hip_ok(hipStreamSynchronize(stream), "restore sync");
    }
};

}  // namespace strix::glm::engine
