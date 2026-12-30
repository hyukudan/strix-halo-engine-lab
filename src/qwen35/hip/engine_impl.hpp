#pragma once

// Internal state of the native HIP engine, shared by its execution phases.
// qwen35 HIP window engine (see include/strix/qwen35/hip_engine.hpp). Moved from apps/hip_qwen35_decode_main.hip and extended
// with the multi-token verify window (forward_rows + commit(k)): the window writes the GDN matrices to a spare buffer
// (core/window_state_buffers.hpp); commit(all) swaps the buffers' roles, commit(k < rows) replays k rows on the untouched one.
// Binds shared cores only: core/dense_linear (gemv_rows + weight_decode), attn_core/dense_decode, ops/norm/norm_device,
// hip_gdn_decode_step_dims (R1 GDN launcher path, swish gated norm).
// Home: specific = layer composition; every kernel is shared.
#include "strix/serve/device_sampled_windows.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "strix/hip_token_sampling_device.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/qwen35/hip_engine.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "strix/env_flags.hpp"
#include "strix/pair/int8_g256_wire.hpp"
#include "strix/core/loop_adapter.hpp"
#include "strix/core/loop_lora_group.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/session/kv_block_pool.hpp"
#include "strix/session/slot_book.hpp"
#include "strix/session/slot_row_map.hpp"
#include "strix/hip_gdn_dims.hpp"
#include "strix/session/recurrent_round.hpp"
#include "strix/pair/tp_layout.hpp"
#include "../../core/dense_wide_scratch.hpp"
#include "../../core/iu4a4_dense_types.hpp"
#include "strix/attn/kv_bf16_window.hpp"
#include "../../core/window_state_buffers.hpp"
#include "../../core/recurrent_slot_store_hip.hpp"
#include "strix/qwen/prefill_allocation.hpp"
#include "../../core/layer_set.hpp"
#include "../../core/hip_screened_head.hpp"
#include "strix/core/screen_head_rot_device.cuh"
#include "strix/qwen35/screen_head_rot_bind.hpp"
#include "../../hip/core/hw_queue_probe.hpp"
#include "../../spec/adaptive_mtp_planner.hpp"

#define HK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); } while (0)

namespace strix::core { struct NullSite; }
namespace strix::attn_core::split_decode { enum class Read : std::uint32_t; }
namespace strix::attn_core::dense_decode { struct Params; }

namespace strix::qwen35 {

namespace hip_engine_detail {

struct Tensor {
    std::uint8_t* data = nullptr;
    unsigned inputs = 0, outputs = 0, fmt = 0;  // fmt: ggml type 0 f32, 1 f16, 8 q8_0, 30 bf16, 200 IU4 g64 (shared pack)
    std::size_t bytes = 0, row_bytes = 0;
    std::uint8_t* a4 = nullptr;  // STRIX_DENSE_A4W4: rotated W4 codes (core/iu4a4_dense.hpp), requantised at load
    float* a4_step = nullptr;
};
constexpr unsigned kMaxRows = HipEngine::max_rows();
constexpr unsigned kSplitTile = 256U;  // decode_kv split / kv8: positions per split-K block (attn_core/split_decode.hpp)

struct Layer {
    Tensor attn_norm, post_norm, gate, up, down;
    Tensor qkv, z, beta, alpha, conv, dt, a, snorm, out;  // gdn
    Tensor q, k, v, o, qnorm, knorm;                      // attention
    float* gdn_state = nullptr;
    std::uint16_t* conv_state = nullptr;
    std::uint16_t *k_cache = nullptr, *v_cache = nullptr;
    std::uint16_t* v_t = nullptr;  // V^T copy for the wide-window flash attention (prefill_rows > 16 only)
    // Shadow of the K / V cache (HipEngineOptions::decode_kv kv8 / kv4 / fp4 only; strix/attn/cache_shadow.hpp
    // kv-shadow-i8g16-v1 / kv-shadow-i4g16-v1 / kv-nvfp4-g16-row-pow2-v1): codes [position][KW] (4-bit forms: [position]
    // [KW / 2] bytes), scale words [position][KW / 16], written by the shared BF16-master writers.
    std::int8_t *k8 = nullptr, *v8 = nullptr;
    std::uint16_t *k8_scale = nullptr, *v8_scale = nullptr;
    // Tensor-parallel rank-local GDN tensors (enable_tp): qkv / z packs of this rank's heads in local order (same tile
    // and scale bytes as the full packs), conv weights of its channels, dt / a of its value heads.
    Tensor tqkv, tz;
    float *tconv = nullptr, *tdt = nullptr, *ta = nullptr;
};

struct WideScratch : core::DenseWideScratch {
    _Float16* xt = nullptr;
    core::iu4a4_dense::Act a4{};  // STRIX_DENSE_A4W4: activation codes / group scales / row bases of one window
};

struct Iu4Scratch { _Float16* xh = nullptr; float *g = nullptr, *u = nullptr; unsigned rows = 16U; };
constexpr unsigned kIu4Fmt = gguf::type_strix_iu4_g64;
attn_core::split_decode::Read decode_read(DecodeKv kv);

bool decode_fuse();
bool a4w4_on();
core::LayerSet a4w4_layers(unsigned layers);
const core::NullSite* dense_null_site(unsigned layers, unsigned width);
strix::attn::KvBf16Window kv_shadow_window();
void linear(const Tensor& w, const float* x, float* out, unsigned rows, hipStream_t s, const WideScratch& wide, const Iu4Scratch& iu4);
void linear_add(const Tensor& w, const float* x, float* out, unsigned rows, hipStream_t s);
bool loop_lora_group(unsigned rows = 1U);
void linear_ready(const Tensor& w, const float* x, bool ready, float* out, unsigned rows, hipStream_t s,
                  const WideScratch& wide, const Iu4Scratch& iu4);
void group_ready(std::initializer_list<std::pair<const Tensor*, float*>> members, const float* x, bool ready, unsigned rows,
                 hipStream_t s, const WideScratch& wide, const Iu4Scratch& iu4);
void mlp_ready(const Tensor& g, const Tensor& u, const Tensor& d, const float* x, float* h, float* out, unsigned rows, hipStream_t s,
               const WideScratch& wide, const Iu4Scratch& iu4);
void mlp(const Tensor& g, const Tensor& u, const Tensor& d, const float* x, float* h, float* out, unsigned rows, hipStream_t s,
         const WideScratch& wide, const Iu4Scratch& iu4);
void glu(const Tensor& g, const Tensor& u, const float* x, float* out, unsigned rows, hipStream_t s, const WideScratch& wide, const Iu4Scratch& iu4);
void rmsnorm(const float* x, const Tensor& gain, unsigned n, float eps, float* y, unsigned rows, hipStream_t s);
void rmsnorm_fused(float* x, const float* res, const Tensor& gain, unsigned n, float eps, float* y, unsigned rows, _Float16* xh,
                   hipStream_t s);

}  // namespace hip_engine_detail

using namespace hip_engine_detail;

struct HipEngine::Impl {
    HipEngineOptions opt;
    std::string graph_arch;
    WideScratch wide;
    Iu4Scratch iu4;  // IU4 dense weights: FP16 activations + F32 gate/up windows of kMaxRows rows
    Config cfg;
    hipStream_t stream = nullptr;
    unsigned H = 0, V = 0, D = 0, QW = 0, KW = 0, I = 0, GV = 0, GC = 0, GH = 0;
    Tensor embd, onorm, head;
    std::vector<Layer> L;
    std::vector<unsigned> gdn_index;  // trunk-first state slot -> recurrent ordinal (~0U for attention / unowned)
    unsigned n_gdn = 0;               // owned GDN layers: state, backup, conv and raw slices are sized by it
    std::size_t sb = 0, cb = 0;       // GDN matrix bytes / conv bytes per layer
    std::size_t pass_weight_bytes = 0, kv_pos_bytes = 0, mtp_bytes = 0;
    std::vector<core::loop_bytes::Layer> layer_bytes;  // physical tensor sizes from the loader
    core::RecurrentSlotStoreHip lone_state;
    float *gdn_all = nullptr, *bak_state = nullptr;  // views; committed and target roles live in gdn_buf
    core::WindowStateBuffers<float> gdn_buf;
    std::uint16_t *conv_all = nullptr, *bak_conv = nullptr;
    // Deferred one-lane replay retains the prepared operands in the existing replay planes.
    float *raw_qkv = nullptr, *raw_beta = nullptr, *raw_gate = nullptr, *core_r = nullptr;
    float* checkpoints = nullptr;
    unsigned checkpoint_rows = 0;
    std::uint16_t* conv_samples = nullptr;
    std::optional<session::RollbackMode> round_mode;  // empty selects incumbent raw replay
    // The staged packed window projects into the round banks and defers its convolution (set by forward_slots).
    bool packed_deferred = false;
    float *x = nullptr, *xn = nullptr, *qkv = nullptr, *z = nullptr, *beta = nullptr, *gate = nullptr, *core = nullptr, *proj = nullptr,
          *q_in = nullptr, *kk = nullptr, *vv = nullptr, *qn = nullptr, *ctx = nullptr, *gu = nullptr, *logits = nullptr,
          *wide_logits = nullptr;  // all rows of a wide window (quality-gate dumps only; allocated on first use)
    int *d_ids = nullptr, *d_arg = nullptr;
    // Head-pick status (mapped-status head pick): host-mapped word, nonzero after a row saw a non-finite logit.
    struct PickStatus {
        unsigned *host = nullptr, *dev = nullptr;
        void init() {
            HK(hipHostMalloc(reinterpret_cast<void**>(&host), sizeof(unsigned), hipHostMallocMapped | hipHostMallocCoherent));
            *host = 0U;
            HK(hipHostGetDevicePointer(reinterpret_cast<void**>(&dev), host, 0));
        }
        // After a stream sync: throws (and clears) when a pick since the last check saw a non-finite logit.
        void check(const char* what) const {
            const unsigned st = *static_cast<volatile unsigned*>(host);
            if (st == 0U) return;
            *static_cast<volatile unsigned*>(host) = 0U;
            throw std::runtime_error(std::string(what) + ": non-finite logits in a picked row (status " + std::to_string(st) +
                                     (st & 2U ? ", no finite value)" : ")"));
        }
        PickStatus() = default;
        PickStatus(const PickStatus&) = delete;
        PickStatus& operator=(const PickStatus&) = delete;
        ~PickStatus() { if (host) (void)hipHostFree(host); }
    } pick;
    std::optional<core::hip_screened_head::ResidentScreen> screen;
    struct RotScreen {
        using Config = qwen35::Qwen35RotHead::Config;
        core::screen_head_rot::IndexFor<Config>* index = nullptr;
        core::screen_head_rot::WorkspaceFor<Config>* workspace = nullptr;
        float* part_val = nullptr;
        unsigned* part_id = nullptr;
        unsigned* bad = nullptr;
        float sigma = 9.42F;
        // Fp16Act = true matches dense_linear_iu4::to_f16_value activation rounding.
        core::screen_head_rot::TiledIu4Head<Config::columns, Config::size, true> head{};
        RotScreen() = default;
        RotScreen(const RotScreen&) = delete;
        RotScreen& operator=(const RotScreen&) = delete;
        ~RotScreen() {
            auto fr = [](auto* p) { if (p) (void)hipFree(p); };
            fr(index); fr(workspace); fr(part_val); fr(part_id); fr(bad);
        }
    };
    std::unique_ptr<RotScreen> rot_screen;
    struct ScreenReply {
        HipGreedyRowsReply *host = nullptr, *dev = nullptr;
        unsigned capacity = 0;
        void init(unsigned lanes) {
            if (host) {
                (void)hipHostFree(host);
                host = dev = nullptr;
                capacity = 0;
            }
            HK(hipHostMalloc(reinterpret_cast<void**>(&host), std::size_t(lanes) * sizeof(HipGreedyRowsReply),
                             hipHostMallocMapped | hipHostMallocCoherent));
            std::memset(host, 0, std::size_t(lanes) * sizeof(HipGreedyRowsReply));
            HK(hipHostGetDevicePointer(reinterpret_cast<void**>(&dev), host, 0));
            capacity = lanes;
        }
        ScreenReply() = default;
        ScreenReply(const ScreenReply&) = delete;
        ScreenReply& operator=(const ScreenReply&) = delete;
        ~ScreenReply() { if (host) (void)hipHostFree(host); }
    } screen_reply;
    struct DeferredHead {
        const float* input = nullptr;  // device [rows][H] normalized hidden rows
        float* output = nullptr;       // device [rows][V] logits buffer
        unsigned rows = 0;
        bool contains(const float* ptr, unsigned vocab) const noexcept {
            if (!rows || !output || !ptr) return false;
            const auto base = reinterpret_cast<std::uintptr_t>(output);
            const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
            const auto span = std::size_t(rows) * vocab * sizeof(float);
            return addr >= base && addr - base < span;
        }
    };
    DeferredHead deferred_trunk_head;
    DeferredHead deferred_mtp_head;
    unsigned committed = 0, pending = 0;
    bool decode_failed = false;
    struct SlotAllocation {
        void operator()(std::byte* ptr) const noexcept { (void)hipFree(ptr); }
    };
    static constexpr unsigned kKvBlockRows = 64;
    using SlotStorage = std::unique_ptr<std::byte, SlotAllocation>;
    struct SlotImage {
        struct Span {
            std::uint64_t first = 0;
            std::uint32_t count = 0;
            std::uint64_t row = 0;
        };
        std::uint64_t override_until = 0;
        std::uint32_t token = 0, pos_extent = 0;
        std::array<std::uint8_t, 32> axis{};
        std::vector<Span> spans;
        std::uint16_t* rows = nullptr;      // device BF16 [image_rows][H]
        std::int64_t* positions = nullptr;  // device [pos_extent][3] KV-aligned
        SlotImage() = default;
        SlotImage(const SlotImage&) = delete;
        SlotImage& operator=(const SlotImage&) = delete;
        ~SlotImage() {
            if (rows) (void)hipFree(rows);
            if (positions) (void)hipFree(positions);
        }
    };
    struct Slot {
        SlotStorage storage;
        std::vector<std::size_t> blocks;
        std::vector<std::uint16_t*> block_ptrs;
        float* matrix = nullptr;
        float* spare = nullptr;
        std::uint16_t* conv = nullptr;
        std::uint16_t* conv_backup = nullptr;
        std::uint16_t** kv_table = nullptr;
        std::uint16_t* linear_kv = nullptr;
        SlotStorage mtp_kv;  // MTP K then V, max_positions each (with load_mtp; allocated at the slot's first reset)
        std::shared_ptr<SlotImage> image;  // opt-in image prompt override; null on text-only slots
    };
    const SlotImage* active_image = nullptr;  // non-null only during a solo image prefix forward
    float* mrope_buf = nullptr;               // lazily allocated [rows * rot_dim] M-RoPE (cos, sin) table
    std::size_t mrope_floats = 0;
    // Lengths, batch layout (row offset, first position), the staged window and its per-group commit: the shared book.
    using SlotGroup = session::SlotBook::Group;
    // Attention run of an MTP pass: rows [row0, row0 + rows) at positions pos .. pos + rows - 1 of one MTP cache.
    struct AttnRun {
        unsigned row0 = 0, rows = 0, pos = 0;
        std::uint16_t *k = nullptr, *v = nullptr;
    };
    struct MtpOneLaunch;
    session::KvBlockPool<SlotStorage> slot_kv;
    std::vector<Slot> slots;
    session::SlotBook book;
    HipRowsOut slot_out;
    serve::DeviceWindowSampler<HipTokenSamplerDevice> token_sampler;
    unsigned score_rows = 0, score_first = 0;
    std::array<unsigned, HipEngine::max_packed_slots()> score_prompt_ends{};
    unsigned score_prompt_count = 0;
    // MTP round on packed slots (mtp_slot_rows): the lone MTP cache pointers (restored before MtpData frees them), the
    // round's device ids, their pinned read and the staged hidden inputs of one pass.
    std::uint16_t *mtp_home_k = nullptr, *mtp_home_v = nullptr;
    int* round_feed = nullptr;
    std::uint32_t* round_host = nullptr;
    float* mtp_hin = nullptr;
    unsigned own_begin = 0, own_end = 0;  // owned layer range (HipEngineOptions::layer_begin / layer_end)
    unsigned stage_begin = 0, stage_end = 0;  // prefill stage range inside the owned one (set_stage; default = owned)
    std::uint64_t prefill_kv_windows = 0;
    unsigned win_vt_from = 0;             // vt_from of the current window (set by its first range)
    // Wide-window attention (rows > 16, FAST): shared flash over the BF16 cache (attn_core/dense_decode_flash.hpp).
    // vt_valid = positions whose V^T copy matches the cache (any other cache write lowers it).
    unsigned vt_valid = 0, vt_stride = 0;
    float* fws = nullptr;
    std::size_t fws_floats = 0;
    unsigned* ffail = nullptr;
    // Decode windows (rows <= 16) under HipEngineOptions::decode_kv split / kv8: the shared split-K walk
    // (attn_core/split_decode.hpp) over the BF16 cache or its Int8G16 shadow. kv8_valid = positions whose shadow rows
    // match the cache (any other cache write lowers it, as vt_valid); win_kv8_from = the window's first stale row.
    float* split_ws = nullptr;
    unsigned* kv8_fail = nullptr;
    unsigned kv8_valid = 0, win_kv8_from = 0;
    void finish_kv(Layer& y, unsigned n, unsigned pos, float scale, bool split);
    bool split_on() const { return opt.decode_kv != DecodeKv::exact && split_ws != nullptr && !tp.on; }
    // Full-attention decode on the shared prepared BF16 core (HipEngineOptions::decode_attn_core; adapter
    // decode_attn_core_hip.hpp). core_group 0 = dense_decode everywhere (every run without the option, EXACT included).
    unsigned core_group = 0;
    float* core_ws = nullptr;
    std::size_t core_ws_floats = 0;
    unsigned* core_fail = nullptr;
    std::uint16_t* core_zero = nullptr;
    unsigned core_fill_cus = 0;  // STRIX_HIP_DECODE_SPLIT_FILL compute units of the core route (0 = per-row rule)
    unsigned core_on() const { return tp.on ? 0U : core_group; }
    bool wide_flash(unsigned n) const {
        static const bool off = strix::envcfg::choice("STRIX_Q35_WIDE_ATTN", {"flash", "decode"}, 0) == 1;
        return n > kMaxRows && vt_stride && !off;
    }

    unsigned slot_group_rows() const { return opt.slot_group_rows; }
    unsigned scratch_rows() const { return std::max({kMaxRows, opt.prefill_rows, opt.packed_rows, slot_group_rows()}); }

    // MTP layer (load_mtp): own tensors, own bf16 KV (max_positions), own scratch; the trunk's embedding / lm_head are shared.
    struct MtpData {
        bool ok = false;
        Layer blk;
        Tensor enorm, hnorm, shnorm, eh;
        float *tA = nullptr, *tB = nullptr, *cat = nullptr, *mx = nullptr, *mxn = nullptr, *hpost = nullptr, *mlogits = nullptr;
        int *ids = nullptr, *top = nullptr;
        int* feed = nullptr;                 // device-fed chain: HipEngine::kMtpFeedSlots picked ids
        std::uint32_t* feed_host = nullptr;  // pinned staging of mtp_feed_read
        // Same order as dense_mtp_weights.
        std::array<Tensor*, 15> weights() {
            return {&blk.attn_norm, &blk.post_norm, &blk.gate, &blk.up, &blk.down, &blk.q, &blk.k, &blk.v,
                    &blk.o, &blk.qnorm, &blk.knorm, &enorm, &hnorm, &shnorm, &eh};
        }
        ~MtpData() {
            auto fr = [](auto* p) { if (p) (void)hipFree(p); };
            for (auto* t : weights()) fr(t->data);
            fr(blk.k_cache); fr(blk.v_cache);
            for (auto* p : {tA, tB, cat, mx, mxn, hpost, mlogits}) fr(p);
            fr(ids); fr(top); fr(feed);
            if (feed_host) (void)hipHostFree(feed_host);
        }
    } mtp;
    // Draft-only subset head (set_draft_rows): compact IU4 columns of `head` (dcols columns, tile stride dcols / 16) and the
    // slot -> source group table. Grow-only buffers.
    strix::spec::DraftRows* drows = nullptr;
    std::uint8_t* dhead = nullptr;
    std::uint32_t* d_dmap = nullptr;
    std::size_t dhead_cap = 0;
    std::uint32_t dmap_cap = 0, dcols = 0;

    // Looped depth (load_loop_adapter). Adapter projections are BF16 rows of the shared dense family (the pack's FP32
    // rows rounded once), gains / gates FP32; per-pass layers share the trunk weights of L and own their KV / GDN state.
    struct LoopLora {
        core::AdapterSite site{};
        Tensor a;               // [rank][in]
        std::vector<Tensor> tp_b;  // column shares of b for the compact TP walk
        std::vector<Tensor> b;  // [out][rank] x rank scale: one per pass 1..T-1 (core) or one (coda)
    };
    struct LoopLayer {
        std::vector<LoopLora> lora;
        // The sites that read the layer's input norm (strix/core/loop_lora_group.hpp): their A rows live in one
        // allocation, a_in is the stacked projection and each member's LoopLora::a a view of its rows.
        core::LoraInputGroup group{};
        Tensor a_in;
        Tensor norm, mix_a, mix_b;               // core steps: the mixer
        std::vector<float*> gamma, kappa;        // pass 1..T-1, [H]
        const LoopLora* find(core::AdapterSite s) const {
            for (const auto& l : lora) if (l.site == s) return &l;
            return nullptr;
        }
        bool mlp_lora() const { return find(core::AdapterSite::mlp_up) || find(core::AdapterSite::mlp_down); }
    };
    struct LoopData {
        bool on = false;
        core::LoopPlan plan{};
        float omega = 0.0F;
        core::ThinkingRows think;
        Tensor norm_a, norm_s, entry_as, entry_aa, entry_b;
        std::vector<float*> gate_state, gate_mix;     // pass 1..T-1, [H]
        std::vector<LoopLayer> layers;                // by physical layer (empty lora / no mixer: none)
        std::vector<Layer> pass_layers;  // extra visits in trunk_first_slot order, weights alias L
        std::uint64_t pending_think_mask = 0;
        std::size_t t_floats = 0;  // capacity of one window of t (rank_max x scratch rows)
        float *anchor = nullptr, *m_prev = nullptr, *ns = nullptr, *na = nullptr, *ta = nullptr, *t = nullptr,
              *delta = nullptr, *g = nullptr, *u = nullptr;
        std::uint8_t* think_dev = nullptr;
        struct DeviceFree { void operator()(void* p) const noexcept { (void)hipFree(p); } };
        struct HostFree { void operator()(void* p) const noexcept { (void)hipHostFree(p); } };
        std::unique_ptr<std::uint8_t, HostFree> think_host;  // pinned, rows of the window
        std::vector<std::unique_ptr<void, DeviceFree>> owned;
        core::loop_bytes::Footprint bytes;

        template <typename Elem> Elem* loop_alloc(std::size_t size) {
            Elem* p = nullptr;
            HK(hipMalloc(&p, size));
            owned.push_back(std::unique_ptr<void, DeviceFree>(p));
            HK(hipMemset(p, 0, size));  // padded scratch rows may be read by the row buckets
            return p;
        }
        float* loop_f32(const std::vector<float>& v, unsigned visits = 1U) {
            const auto size = core::loop_bytes::mul(v.size(), sizeof(float));
            bytes.adapter_weight(size, visits);
            auto* p = loop_alloc<float>(size);
            HK(hipMemcpy(p, v.data(), size, hipMemcpyHostToDevice));
            return p;
        }
        Tensor loop_gain(const std::vector<float>& v, unsigned visits = 1U) {  // FP32 gain of the shared rmsnorm
            Tensor tensor;
            tensor.data = reinterpret_cast<std::uint8_t*>(loop_f32(v, visits));
            tensor.inputs = unsigned(v.size()); tensor.outputs = 1U; tensor.fmt = 0U; tensor.bytes = tensor.row_bytes = v.size() * 4U;
            return tensor;
        }
        Tensor loop_rows(const core::AdapterMatrix& m, unsigned visits = 1U) {  // BF16 rows of the shared dense family
            std::vector<std::uint16_t> h(m.w.size());
            for (std::size_t i = 0; i < h.size(); ++i) h[i] = numeric::bf16_bits::float_to_bf16(m.w[i]);
            Tensor tensor;
            tensor.bytes = core::loop_bytes::mul(h.size(), sizeof(std::uint16_t));
            bytes.adapter_weight(tensor.bytes, visits);
            tensor.data = loop_alloc<std::uint8_t>(tensor.bytes);
            HK(hipMemcpy(tensor.data, h.data(), tensor.bytes, hipMemcpyHostToDevice));
            tensor.inputs = m.cols; tensor.outputs = m.rows; tensor.fmt = 30U; tensor.row_bytes = std::size_t(m.cols) * 2U;
            return tensor;
        }
    } lp;

    struct FfnBinding {
        std::uint64_t workspace_generation;
        const float *x, *xn, *gu, *proj;
        const _Float16* xh_pre;
        std::array<const void*, 8> wide;
        const _Float16* iu4_xh;
        const float *iu4_gate, *iu4_up;
        unsigned iu4_rows;
        unsigned rows, last_layer;
        bool fused, iu4_reference;
        bool operator==(const FfnBinding&) const = default;
    };
    std::uint64_t ffn_workspace_generation = 0;
    using FfnGraphs = ::strix::serve::ForwardGraphs<FfnBinding, 16>;
    std::optional<FfnGraphs> ffn_graphs;
    struct LoopWindow {
        bool fuse;
        _Float16* xh_pre;
        FfnGraphs::Programs* programs;
        const float* carry = nullptr;
        bool defer = false;
    };

    ~Impl() {
        if (stream) (void)hipStreamSynchronize(stream);
        ffn_graphs.reset();
        rot_screen.reset();
        auto fr = [](auto* p) { if (p) (void)hipFree(p); };
        if (mtp_home_k) {  // a slot's MTP cache may be selected: MtpData frees the lone one
            mtp.blk.k_cache = mtp_home_k;
            mtp.blk.v_cache = mtp_home_v;
        }
        fr(round_feed); fr(mtp_hin);
        if (round_host) (void)hipHostFree(round_host);
        auto fn = [&](Tensor& t) { fr(t.data); fr(t.a4); fr(t.a4_step); };
        fn(embd); fn(onorm); fn(head);
        for (auto& y : L)
            for (Tensor* t : {&y.attn_norm, &y.post_norm, &y.gate, &y.up, &y.down, &y.qkv, &y.z, &y.beta, &y.alpha, &y.conv, &y.dt,
                              &y.a, &y.snorm, &y.out, &y.q, &y.k, &y.v, &y.o, &y.qnorm, &y.knorm}) fn(*t);
        for (auto& y : L) { fr(y.k_cache); fr(y.v_cache); fr(y.v_t); fr(y.k8); fr(y.v8); fr(y.k8_scale); fr(y.v8_scale); }
        fr(fws); fr(ffail); fr(split_ws); fr(kv8_fail); fr(core_ws); fr(core_fail); fr(core_zero);
        fr(mrope_buf);
        fr(checkpoints); fr(conv_samples);
        for (auto* p : {core_r, x, xn, qkv, z, beta, gate, core, proj, q_in, kk, vv,
                        qn, ctx, gu, logits, wide_logits}) fr(p);
        fr(d_ids); fr(d_arg);
        fr(dhead); fr(d_dmap);
        fr(wide.codes); fr(wide.deltas); fr(wide.g); fr(wide.u); fr(wide.xt);
        fr(wide.a4.codes); fr(wide.a4.u); fr(wide.a4.base);
        fr(iu4.xh); fr(iu4.g); fr(iu4.u);
        for (auto& y : L) { fr(y.tqkv.data); fr(y.tz.data); fr(y.tconv); fr(y.tdt); fr(y.ta); }
        for (auto* j : {&tp.core, &tp.ctx, &tp.hid, &tp.mlp, &tp.head}) { fr(j->base); fr(j->stride); }
        fr(tp.sel_vh); fr(tp.slots); fr(tp.picks); fr(tp.bfull); fr(tp.afull); fr(tp.hslots); fr(tp.wslots); fr(tp.didx);
        if (stream) (void)hipStreamDestroy(stream);
    }

    template <class T> static void alloc0(T** p, std::size_t bytes) {
        if (bytes == 0) { *p = nullptr; return; }  // e.g. no GDN layer in this rank's range
        HK(hipMalloc(p, bytes));
        HK(hipMemset(*p, 0, bytes));
    }

    void load_a4(unsigned rows, unsigned maxin,
                 const std::optional<weight::PrefillAllocation>& allocation);

    void load(const std::string& path);

    void reset_state(LoopData& data);
    void reset_state() { reset_state(lp); }

    std::size_t qkv_round_stride() const { return std::size_t{opt.packed_rows} * GC; }
    std::size_t scalar_round_stride() const { return std::size_t{opt.packed_rows} * GH; }
    std::size_t matrix_stride() const { return sb / sizeof(float); }
    std::size_t conv_stride() const { return cb / sizeof(std::uint16_t); }
    std::size_t checkpoint_stride() const { return checkpoint_rows * matrix_stride(); }

    void allocate_recurrent(unsigned count);
    Layer& state_layer(unsigned index) {
        return index < cfg.layers ? L[index] : lp.pass_layers[index - cfg.layers];
    }
    void point_gdn_layers() {
        for (unsigned l = 0; l < gdn_index.size(); ++l) {
            if (gdn_index[l] == ~0U) continue;
            const std::size_t gi = gdn_index[l];
            auto& y = state_layer(l);
            y.gdn_state = gdn_buf.committed_at(gi * matrix_stride());
            y.conv_state = conv_all + gi * conv_stride();
        }
    }

    void begin_gdn_row_span(unsigned rows);

    struct GdnProjections { float *qkv, *beta, *gate; };

    GdnProjections gdn_projections(std::size_t layer, bool defer) const {
        if (defer && round_mode == session::RollbackMode::replay)
            return {raw_qkv + layer * qkv_round_stride(), raw_beta + layer * scalar_round_stride(),
                    raw_gate + layer * scalar_round_stride()};
        return {qkv, beta, gate};
    }

    void save_gdn_projections(GdnProjections projection, std::size_t layer,
                              unsigned qkv_elements, unsigned scalar_elements) const;

    void bind_gdn_row_span(HipGdnDimsStep& step, std::size_t layer) const {
        step.matrix_out = gdn_buf.target_at(layer * matrix_stride());
        if (!round_mode) {
            const auto channels = (2U * step.key_heads + step.value_heads) * step.head_dim;
            save_gdn_projections({step.qkv, step.beta, step.gate}, layer, step.rows * channels, step.rows * step.value_heads);
            return;
        }
        step.conv_out = bak_conv + layer * conv_stride();
        if (step.rows > 1U) {
            step.conv_tape = conv_samples + layer * qkv_round_stride();
            if (round_mode == session::RollbackMode::tape) {
                step.checkpoints = checkpoints + layer * checkpoint_stride();
                step.checkpoint_stride = matrix_stride();
            }
        }
    }

    void replay_legacy(unsigned keep);

    void commit_gdn_row_span(unsigned keep);

    // ---------------- exact tensor-parallel decode (HipEngine::enable_tp) ----------------
    // Rank r computes the columns / heads of its shares with the one-rank kernels (core::dense_iu4::run_cols, the GDN
    // step on compact local heads, dense_decode on its kv heads) and joins the others' after 4 all-gathers per layer:
    // GDN core / attention ctx (input of out / o), out / o output, silu(gate) * up (input of down), down output. Norms,
    // residual adds, embedding and beta / alpha stay replicated (same inputs, same kernels, same bits); the MTP drafter
    // is replicated too, or split the same way (mtp_run_tp, STRIX_TP_SPLIT_DRAFT).
    // Why not fewer: out / o / down outputs feed the residual + rmsnorm (whole row), and their inputs are split by
    // head / column; removing the input gather needs a K split whose partials join in the one-rank wave order (next lever).
    struct TpJoin {
        int *base = nullptr, *stride = nullptr;
        unsigned cols = 0, maxw = 0;
    };
    struct Tp {
        bool on = false, full_logits = false, head_split = false;
        unsigned rank = 0, ranks = 1;
        HipEngine::TpGather gather{};
        unsigned kb = 0, nk = 0, hq0 = 0, nq = 0, kv0 = 0, nkv = 0;      // GDN key heads, q heads, kv heads of this rank
        unsigned gc = 0, gv = 0, gh = 0;                                 // local qkv channels, value width, value heads
        unsigned oc0 = 0, ocn = 0, gu0 = 0, gun = 0, hd0 = 0, hdn = 0;   // column shares: hidden (out/o/down), mlp, head
        int* sel_vh = nullptr;                                           // local value head -> global (beta / alpha)
        TpJoin core, ctx, hid, mlp, head;
        float* slots = nullptr;  // ranks x slot_floats
        float* picks = nullptr;  // ranks x pick_floats: split argmax (value, index bits) per row
        unsigned slot_floats = 0, pick_floats = 2U * kMaxRows;
        float *bfull = nullptr, *afull = nullptr;  // replicated beta / alpha rows
        // FP16 gathers (STRIX_TP_F16_GATHER): core / ctx / gu feed only an IU4 GEMV, whose first op is the elementwise
        // FP16 conversion; each rank converts its share, the join writes the GEMV's activation rows (bitwise the same).
        bool f16 = false;
        _Float16* hslots = nullptr;  // ranks x slot_floats halves
        // INT8_G256 wire gathers (STRIX_TP2_WIRE_INT8=1, TP2 only; default off to keep exact FP32/FP16 parity).
        bool int8_wire = false;
        std::uint32_t* wslots = nullptr;  // ranks x wire_words(slot_floats) words
        // Split MTP drafter (STRIX_TP_SPLIT_DRAFT): the MTP layer and the draft head by the trunk's shares + split argmax.
        bool split_draft = false;
        int* didx = nullptr;  // kMaxRows: joined subset argmax (compact column) before the id map
        std::vector<strix::pair::tp::Segment> qkv_channels, value_heads;
        std::vector<double> rates;
        std::uint64_t gathers = 0;
        std::string receipt;
    } tp;

    void tp_dims(const Layer& y, HipGdnDimsStep& g) const {
        g.conv = y.tconv; g.dt = y.tdt; g.a = y.ta;
        g.key_heads = tp.nk; g.value_heads = tp.gh;
    }
    float* tp_slot() const { return tp.slots + std::size_t(tp.rank) * tp.slot_floats; }
    void tp_gather(float* rank_slots, unsigned slot_floats, std::size_t bytes);
    void tp_join(const TpJoin& j, unsigned rows, float* out, std::size_t next_bytes = 0U, bool allow_int8 = true);
    void tp_cols(const Tensor& w, const float* xin, unsigned first, unsigned count, float* out, unsigned out_stride, unsigned rows);
    bool tp_join_x(const TpJoin& j, unsigned rows, float* out, bool need_float = false, std::size_t next_bytes = 0U);
    [[nodiscard]] std::size_t tp_join_bytes(const TpJoin& j, unsigned rows, bool f16_path = false) const noexcept;
    void tp_cols_x(const Tensor& w, const float* xin, bool xh_ready, unsigned first, unsigned count, float* out, unsigned out_stride,
                   unsigned rows);
    void tp_gate_up(const Tensor& g, const Tensor& u, const float* xin, float* out, unsigned rows, bool xh_ready = false,
                    const LoopLayer* ad = nullptr, unsigned fold = 0U);
    void tp_layer(Layer& y, unsigned gi, unsigned n, unsigned pos, LoopWindow& window, bool carry_out,
                  const LoopLayer* ad = nullptr, unsigned fold = 0U);
    HipRowsOut tp_head(unsigned n, LogitRows want);
    HipRowsOut trunk_hidden(unsigned n);
    const float* head_input(const HipRowsOut& out, unsigned first, unsigned rows);
    bool try_screen_head(const float* normalized, unsigned rows, int* out, unsigned* status) const;
    void materialize_head(DeferredHead& d);
    void materialize_logits(const float* ptr);
    // Columns [first, first + count) of a row-major weight (q8_0 / bf16: output column n = bytes [n, n + 1) x row_bytes):
    // the same kernel on a sub-tensor computes each column with the full tensor's arithmetic (grid over outputs).
    static Tensor tp_sub(const Tensor& w, unsigned first, unsigned count) {
        if (w.fmt == kIu4Fmt || !w.row_bytes) throw std::logic_error("tp_sub: row-major weights only");
        Tensor t = w;
        t.data = w.data + std::size_t(first) * w.row_bytes;
        t.outputs = count;
        t.bytes = std::size_t(count) * w.row_bytes;
        return t;
    }
    // A column share of any dense weight into out [rows][count] (IU4: run_cols; row-major: the sub-tensor).
    void tp_part(const Tensor& w, const float* xin, unsigned first, unsigned count, float* out, unsigned rows) {
        if (w.fmt == kIu4Fmt) tp_cols(w, xin, first, count, out, count, rows);
        else linear(tp_sub(w, first, count), xin, out, rows, stream, wide, iu4);
    }
    void tp_part_gate_up(const Tensor& g, const Tensor& u, const float* xin, float* out, unsigned rows) {
        if (g.fmt == kIu4Fmt) tp_gate_up(g, u, xin, out, rows);
        else glu(tp_sub(g, tp.gu0, tp.gun), tp_sub(u, tp.gu0, tp.gun), xin, out, rows, stream, wide, iu4);
    }
    void tp_upload(int** dst, const std::vector<std::int32_t>& v) {
        alloc0(dst, std::max<std::size_t>(v.size(), 1U) * 4U);
        HK(hipMemcpy(*dst, v.data(), v.size() * 4U, hipMemcpyHostToDevice));
    }
    TpJoin tp_make_join(const std::vector<std::vector<strix::pair::tp::Segment>>& per_rank, unsigned cols) {
        const auto m = strix::pair::tp::join_map(per_rank, cols, tp.slot_floats);
        TpJoin j;
        j.cols = cols;
        j.maxw = m.max_width;
        tp_upload(&j.base, m.base);
        tp_upload(&j.stride, m.stride);
        return j;
    }
    Tensor tp_repack(const Tensor& w, const std::vector<strix::pair::tp::Segment>& segs);
    // Rows of `row_bytes` of src for the units of segs, in local order, packed at dst.
    void tp_rows(void* dst, const void* src, const std::vector<strix::pair::tp::Segment>& segs, std::size_t row_bytes) {
        std::size_t at = 0;
        for (const auto& s : segs) {
            HK(hipMemcpyAsync(static_cast<std::uint8_t*>(dst) + at, static_cast<const std::uint8_t*>(src) + s.global * row_bytes,
                              s.count * row_bytes, hipMemcpyDeviceToDevice, stream));
            at += s.count * row_bytes;
        }
    }

    void enable_tp(unsigned rank, const std::vector<double>& rates, HipEngine::TpGather gather, bool full_logits);
    void slice_tp_state();

    HipRowsOut run_tp(const std::uint32_t* tokens, unsigned n, LogitRows want, bool defer);

    HipRowsOut run(const std::uint32_t* tokens, unsigned n, LogitRows want, bool defer) {
        if (decode_failed) throw std::logic_error("Qwen decode state requires reset");
        if (lp.on) return run_looped(0U, cfg.layers, tokens, n, want, defer, false);
        if (tp.on) return run_tp(tokens, n, want, defer);
        return run_range(0U, cfg.layers, tokens, n, want, defer);
    }

    HipRowsOut prefill(const std::uint32_t* tokens, unsigned n, LogitRows want,
                       std::span<const std::uint32_t> taps);

    void null_flip(float* at);
    void configure_slots(unsigned count);

    static std::size_t count_kv_blocks(unsigned rows) {
        return (std::size_t(rows) + kKvBlockRows - 1U) / kKvBlockRows;
    }

    void trim_slot(Slot& slot, unsigned length) noexcept;

    void extend_slot(Slot& slot, unsigned length);

    void release_slot(unsigned index);
    void bind_slot_image(unsigned index, const vision::ImagePromptPlan& plan, const std::array<std::uint8_t, 32>& axis);
    void clear_slot_image(unsigned index);
    const float* prepare_mrope(const attn_core::dense_decode::Params& p, const SlotImage& img);

    void restore_staged(const SlotGroup& work);

    void clear_staged() {
        for (const auto& work : book.pending()) restore_staged(work);
        book.discard();
    }

    void reset_slot(unsigned index);

    // Rows of a lone committed prompt window on one slot: wider than a packed forward on linear slot K/V (the session
    // window kernels: wide prefill attention), 16 on paged slot K/V.
    unsigned slot_prompt_rows() const {
        return qwen35::resolve_slot_prompt_rows(opt.packed_rows, opt.prefill_rows, slot_group_rows(), opt.packed_paged_kv);
    }

    void prefill_slot(const SlotGroup& group, std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top);

    void forward_slots(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> tokens,
                       unsigned eager, std::span<std::uint32_t> top);

    void stage_slots(std::span<const SlotGroup> packed, unsigned eager);

    void commit_slots(std::span<const std::uint32_t> keep);
    void commit_deferred_slot(Slot& slot, const SlotGroup& item, unsigned kept);

    std::size_t packed_slot_state_bytes(unsigned rows) const {
        core::require_single_pass_state(lp.on, "packed_slot_state_bytes");
        if (!opt.packed_paged_kv || opt.decode_kv != DecodeKv::exact || mtp.ok || rows > opt.max_positions)
            throw std::invalid_argument("packed Qwen state requires exact paged KV without MTP");
        return n_gdn * (sb + cb) + std::size_t(rows) * kv_pos_bytes;
    }

    // Copy only committed rows of each K/V plane. The unwritten part of the
    // final page and the spare recurrent buffers are not part of the image.
    template <class Copy>
    void packed_slot_image(const Slot& slot, unsigned rows, Copy&& copy) const {
        if (n_gdn != 0U) {
            copy(slot.matrix, n_gdn * sb);
            copy(slot.conv, n_gdn * cb);
        }
        const auto plane_stride = std::size_t(kKvBlockRows) * KW;
        const auto planes = kv_pos_bytes / (std::size_t(KW) * sizeof(std::uint16_t));
        for (std::size_t block = 0; planes != 0U && rows != 0U; ++block) {
            const auto in_page = std::min(rows, kKvBlockRows);
            for (std::size_t plane = 0; plane < planes; ++plane)
                copy(slot.block_ptrs.at(block) + plane * plane_stride, std::size_t(in_page) * KW * sizeof(std::uint16_t));
            rows -= in_page;
        }
    }

    // ---- MTP on packed slots (load_mtp before configure_slots): each slot owns its MTP K/V; the shared MtpChain of a lane
    // runs on the selected slot, and the round (spec::MtpRoundEngine) runs rows of several slots in ONE MTP pass.
    // Opt-in adaptive MTP depth planner (STRIX_QWEN_ADAPTIVE_MTP=1); disabled by default so existing depth policy is unchanged.
    mutable strix::spec::AdaptiveMtpPlanner mtp_adaptive_planner{};
    bool use_adaptive_mtp_planner = []() {
        const char* v = ::strix::envcfg::lookup_unrecorded("STRIX_QWEN_ADAPTIVE_MTP");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    unsigned adaptive_mtp_choose_k(unsigned remaining_tokens,
                                   unsigned hard_cap = strix::spec::kMaxAdaptiveMtpK) const {
        return use_adaptive_mtp_planner
            ? mtp_adaptive_planner.choose_k(remaining_tokens, hard_cap)
            : hard_cap;
    }
    static void probe_hw_queues_if_enabled(hipStream_t primary) noexcept {
        const char* v = ::strix::envcfg::lookup_unrecorded("STRIX_QWEN_PROBE_HW_QUEUES");
        if (v == nullptr || v[0] != '1' || v[1] != '\0') return;
        strix::hip::core::NonBlockingStreamSet<2> probe_pair;
        if (probe_pair.init(/*before_sync_memcpy=*/true) != hipSuccess) {
            std::fprintf(stderr, "hw_queue_probe: failed to create probe stream pair (err=%d)\n",
                         static_cast<int>(probe_pair.last_error()));
            return;
        }
        const auto report = strix::hip::core::probe_streams_concurrent(probe_pair);
        std::fprintf(stderr, "%s (primary_stream=%p)\n", report.summary().c_str(), static_cast<void*>(primary));
    }
    Slot& mtp_slot(unsigned index, const char* what) {
        if (index >= slots.size() || !slots[index].mtp_kv)
            throw std::logic_error(std::string(what) + ": no slot MTP cache (load_mtp, configure_slots, reset_slot)");
        return slots[index];
    }
    std::uint16_t* mtp_k_of(Slot& slot) const { return reinterpret_cast<std::uint16_t*>(slot.mtp_kv.get()); }
    std::uint16_t* mtp_v_of(Slot& slot) const { return mtp_k_of(slot) + std::size_t(opt.max_positions) * KW; }
    void select_mtp_slot(unsigned index) {
        auto& slot = mtp_slot(index, "select_mtp_slot");
        mtp.blk.k_cache = mtp_k_of(slot);
        mtp.blk.v_cache = mtp_v_of(slot);
    }
    void mtp_slot_rows(const HipEngine::MtpSlotRow* rows, unsigned n, bool post);
    std::uint32_t* mtp_round_feed();
    void mtp_round_read(unsigned n, std::uint32_t* host);

    HipGdnDimsStep gdn_step(const Layer& y, unsigned rows) const {
        HipGdnDimsStep g{};
        g.qkv = qkv; g.beta = beta; g.gate = gate; g.core = core; g.matrix = y.gdn_state; g.z = z;
        g.conv_state = y.conv_state; g.conv = y.conv.data; g.dt = y.dt.data; g.a = y.a.data; g.norm = y.snorm.data;
        g.small_type = 0; g.key_heads = cfg.gdn_key_heads; g.value_heads = GH; g.head_dim = cfg.gdn_key_dim;
        g.kernel = cfg.gdn_conv_kernel; g.rows = rows; g.qk_epsilon = 1e-6F; g.rms_epsilon = cfg.rms_eps;
        g.norm_kind = HipGdnGatedNorm::swish;
        return g;
    }

    void gdn_slots(const Layer& y, std::size_t gi, GdnProjections operands, std::span<const SlotGroup> packed, unsigned eager);

    // One-launch slot walking (STRIX_QWEN_PACKED_ATTN_ONE_LAUNCH, default on; =0 restores one attention launch pair per
    // group): the groups' K/V sit behind one position space of the shared slot caches, group g at positions [g << shift, ...).
    // Rows keep the operations of their lone group launch. Not applicable (per-group launches run) past kRowMapRows rows /
    // groups, for a repeated slot, or when groups << shift would not fit a 32-bit position.
    static bool attn_one_launch() {
        static const bool on = strix::envcfg::flag("STRIX_QWEN_PACKED_ATTN_ONE_LAUNCH", true);
        return on;
    }
    // Position-space shift of the group ranges: 1 << shift >= capacity; false when `groups` ranges do not fit 32 bits.
    bool slot_shift(unsigned groups, unsigned& shift) const {
        shift = 0;
        while ((std::uint64_t(1) << shift) < opt.max_positions) ++shift;
        return groups != 0U && shift < 32U && (std::uint64_t(groups) << shift) <= (std::uint64_t(1) << 32U);
    }
    bool attention_slots_one(const Layer& y, unsigned layer, std::span<const SlotGroup> packed);

    void attention_slots(const Layer& y, unsigned layer, std::span<const SlotGroup> packed);
    void attention_slots_core(const Layer& y, unsigned layer, std::span<const SlotGroup> packed);
    void attend_core_linear(unsigned rows, unsigned pos0, const float* q_rows, const float* q_scratch, float* out,
                            const std::uint16_t* k, const std::uint16_t* v, unsigned slots_cap, unsigned live_requests);

    // ---- looped depth -------------------------------------------------------------------------------------------------
    std::string load_loop_adapter(const core::LoopPlan& plan, const core::LoopAdapterPack& pack, const core::ThinkingRows& think);

    void loop_lora(const LoopLayer* ad, core::AdapterSite s, unsigned slot, const float* in, float* out, unsigned n);
    bool loop_lora_grouped(const LoopLayer* ad, unsigned n) const;
    void loop_lora_inputs(const LoopLayer* ad, bool gdn, unsigned slot, const float* in,
                          const std::array<float*, core::kLoraInputSites>& outs, unsigned n);
    void loop_add(float* acc, const float* rhs, std::size_t count);

    void loop_layer(core::LayerVisit visit, unsigned n, unsigned pos, const LoopLayer* ad, LoopWindow& window, bool cache_only);

    HipRowsOut run_looped(unsigned first, unsigned last, const std::uint32_t* tokens, unsigned n, LogitRows want, bool defer,
                          bool packed, bool last_kv_only = false);

    struct ResidentDecodeRow {
        const std::uint32_t* input = nullptr;
        std::uint32_t* output = nullptr;
        unsigned* status = nullptr;
    };

    HipRowsOut run_range(unsigned first, unsigned last, const std::uint32_t* tokens, unsigned n, LogitRows want, bool defer,
                         std::span<const SlotGroup> packed = {}, unsigned eager = 0,
                         const ResidentDecodeRow* resident = nullptr, bool last_kv_only = false);

    void set_draft_rows(strix::spec::DraftRows* r);
    void draft_rows_sync();

    void load_mtp(const std::string& path, const core::LoopSpec* spec = nullptr);

    HipMtpOut mtp_run_tp(const int* ids, const float* hidden_dev, unsigned n, unsigned pos0, bool want_top, int* top);

    HipMtpOut mtp_run(const std::uint32_t* next_tokens, const float* hidden_dev, unsigned n, unsigned pos0, bool want_top);
    void mtp_kv(const std::uint32_t* next_tokens, const float* hidden_dev, unsigned n, unsigned pos0);
    HipMtpOut mtp_fed(const std::uint32_t* in_host, unsigned in_slot, unsigned out_slot, const float* hidden_dev, unsigned pos,
                      bool want_top);
    void mtp_feed_put(unsigned slot, const std::uint32_t* top_dev);
    void mtp_feed_read(unsigned n, std::uint32_t* host);
    HipMtpOut mtp_layer(const int* ids, const float* hidden_dev, unsigned n, unsigned pos0, bool want_top, int* top,
                        std::span<const AttnRun> runs = {}, const MtpOneLaunch* one = nullptr);
};

}  // namespace strix::qwen35
