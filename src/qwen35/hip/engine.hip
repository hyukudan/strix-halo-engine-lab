// qwen35 HIP window engine (see include/strix/qwen35/hip_engine.hpp). Moved from apps/hip_qwen35_decode_main.hip and extended
// with the multi-token verify window (forward_rows + commit(k)): the window writes the GDN matrices to a spare buffer
// (core/window_state_buffers.hpp); commit(all) swaps the buffers' roles, commit(k < rows) replays k rows on the untouched one.
// Binds shared cores only: core/dense_linear (gemv_rows + weight_decode), attn_core/dense_decode, ops/norm/norm_device,
// hip_gdn_decode_step_dims (R1 GDN launcher path, swish gated norm).
// Home: specific = layer composition; every kernel is shared.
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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "strix/env_flags.hpp"
#include "strix/core/loop_adapter.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/qwen35/iu4_draft_head.hpp"
#include "strix/spec/draft_rows.hpp"
#include "strix/session/kv_block_pool.hpp"
#include "strix/session/slot_book.hpp"
#include "strix/hip_gdn_dims.hpp"
#include "strix/owned_layer_ordinals.hpp"
#include "strix/pair/tp_layout.hpp"
#include "../../attn_core/dense_decode.hpp"
#include "../../attn_core/dense_decode_flash.hpp"
#include "../../attn_core/cache_shadow.hpp"
#include "../../attn_core/split_decode.hpp"
#include "../../core/dense_linear.hpp"
#include "../../core/hip_range_weight_loader.hpp"
#include "../../core/dense_linear_iu4.hpp"
#include "../../core/tp_join.hpp"
#include "../../xport/tp_join_map_hip.hpp"
#include "../../core/window_state_buffers.hpp"
#include "../../core/recurrent_slot_store_hip.hpp"
#include "../../core/a4_tiles.hpp"
#include "../../core/iu4a4_dense.hpp"
#include "../../core/layer_set.hpp"
#include "../../core/null_perturb.hpp"
#include "../../core/f16_dense_iu4.hpp"
#include "../../core/f16_dense_q8a8.hpp"
#include "../../core/embedding_rows_hip.hpp"
#include "../../core/head_argmax_mapped_hip.hpp"
#include "../../core/pointwise.hpp"
#include "../../core/row_copy_device.hpp"
#include "../../core/loop_adapter_device.hpp"
#include "../../ops/a8/a8_quant_device.hpp"
#include "../../ops/glu/glu_device.hpp"
#include "../../ops/norm/norm_device.hpp"
#include "../../ops/norm/row_reduction.hpp"

namespace strix::qwen35 {
namespace {
using namespace strix;
namespace dl = core::dense_linear;
namespace wd = core::weight_decode;

#define HK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_)); } while (0)

// RMSNorm through the shared ops/norm kernel: F32 stored gains (1+w); reciprocal = 1/sqrt (as the attention prep).
struct NormTraits {
    using Input = float;
    using Output = float;
    using Scale = float;
    using ScaleFormat = int;
    static constexpr auto reduction_order = ops::norm::ReductionOrder::lane_strided_fma_lds_halving;
    template <unsigned L> __device__ __forceinline__ static float reduce(float* s, float part) {
        return ops::norm::lds_halving_sum<L>(s, part);
    }
    __device__ __forceinline__ static float inv_sqrt(float x) { return 1.0F / sqrtf(x); }
    __device__ __forceinline__ static float load(const float* w, int, unsigned i) { return w[i]; }
};

struct Tensor {
    std::uint8_t* data = nullptr;
    unsigned inputs = 0, outputs = 0, fmt = 0;  // fmt: ggml type 0 f32, 1 f16, 8 q8_0, 30 bf16, 200 IU4 g64 (shared pack)
    std::size_t bytes = 0, row_bytes = 0;
    std::uint8_t* a4 = nullptr;  // STRIX_DENSE_A4W4: rotated W4 codes (core/iu4a4_dense.hpp), requantised at load
    float* a4_step = nullptr;
};
constexpr unsigned kMaxRows = HipEngine::max_rows();
constexpr unsigned kSplitTile = 256U;  // decode_kv split / kv8: positions per split-K block (attn_core/split_decode.hpp)

class Loader {
public:
    // Bytes reach the device through the shared range loader (core::HipRangeWeightLoader): parallel unbuffered reads
    // into pinned staging overlapped with the uploads. load() only queues; ready() is the one wait, before any use.
    explicit Loader(const std::string& path) : info_(gguf::read_file(path)), file_(path) {
        for (const auto& t : info_.tensors) by_name_[t.name] = &t;
    }
    const gguf::FileInfo& info() const { return info_; }
    const gguf::TensorInfo* find(const std::string& name) const {
        for (const char* suffix : {"", ".weight", ".bias"}) {
            auto it = by_name_.find(name + suffix);
            if (it != by_name_.end()) return it->second;
        }
        return nullptr;
    }
    Tensor load(const std::string& name) {
        const auto* t = find(name);
        if (!t) throw std::runtime_error("missing tensor " + name);
        Tensor r;
        r.fmt = t->ggml_type;
        r.bytes = t->byte_size;
        r.inputs = unsigned(t->dimensions.at(0));
        r.outputs = t->dimensions.size() > 1 ? unsigned(t->dimensions[1]) : 1U;
        const auto g = gguf::tensor_type_geometry(t->ggml_type);
        if (!g) throw std::runtime_error("unsupported ggml type for " + name);
        r.row_bytes = std::size_t(r.inputs / g->block_elements) * g->block_bytes;
        HK(hipMalloc(&r.data, r.bytes));
        file_.load(t->absolute_offset, r.bytes, reinterpret_cast<std::uint8_t*>(r.data));
        total_ += r.bytes;
        return r;
    }
    // Every tensor queued so far is in device memory (rethrows the first read or upload failure); one receipt line.
    void ready(bool quiet) {
        file_.ready();
        if (!quiet)
            std::printf("%s\n", core::weight_load_line(file_.stats(), file_.peak_pinned_bytes(), file_.options()).c_str());
    }
    std::size_t total() const { return total_; }

private:
    gguf::FileInfo info_;
    core::HipRangeWeightLoader file_;
    std::map<std::string, const gguf::TensorInfo*> by_name_;
    std::size_t total_ = 0;
};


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

dl::View view(const Tensor& t) { return {t.data, t.inputs, t.outputs, t.row_bytes}; }

// Rows 9..16: four outputs per wave (store epilogue) so each activation read feeds 4 outputs (T=1 re-reads 64 B of
// activations per weight and is L2-bound: 16 rows 827 ms, T=2 414, T=4 305-323); gate/up (two accumulator sets) keep T=2
// (T=4 spills 176-252 B/lane scratch). Rows <= 8: two outputs per wave (unchanged).
template <unsigned Rows, wd::Format F, dl::Epilogue E>
void launch_dense(const Tensor& w, const Tensor& up, const float* x, float* out, unsigned rows, hipStream_t s) {
    constexpr unsigned T = Rows <= 8U ? 2U : (E == dl::Epilogue::silu_mul ? 2U : 4U);
    STRIX_HIP_LAUNCH(Rdna3Layout, dl::kernel<Rows, T, F, E><<<(w.outputs + 4U * T - 1U) / (4U * T), 128, 0, s>>>(view(w), view(up), x, out, rows));
}
// Rows are padded to the next of 1/2/4/8/16 over kMaxRows-sized scratch (pad rows read, not stored); every row is
// independent.
template <wd::Format F, dl::Epilogue E>
void dispatch_rows(unsigned rows, const Tensor& w, const Tensor& up, const float* x, float* out, hipStream_t s) {
    if (rows <= 1U) launch_dense<1, F, E>(w, up, x, out, rows, s);
    else if (rows <= 2U) launch_dense<2, F, E>(w, up, x, out, rows, s);
    else if (rows <= 4U) launch_dense<4, F, E>(w, up, x, out, rows, s);
    else if (rows <= 8U) launch_dense<8, F, E>(w, up, x, out, rows, s);
    else launch_dense<16, F, E>(w, up, x, out, rows, s);
}
// ---- wide windows (rows > 16): FAST dense-q8a8-f16-v1 of the shared f16_dense_tall core --------------------------------
// One engine per process binds these scratch buffers (set by Impl); rows beyond the exact 16-row sweep go through them.
// + xt: FP16 x tiles of the x16 form of the IU4 wide GEMM (rows x max inputs, f16_dense_tall::x16_bytes).
struct WideScratch : core::DenseWideScratch {
    _Float16* xt = nullptr;
    core::iu4a4_dense::Act a4{};  // STRIX_DENSE_A4W4: activation codes / group scales / row bases of one window
};

bool wide_ok(const Tensor& t, const WideScratch& wide) { return wide.codes && t.fmt == 8U && t.inputs % 128U == 0U && t.outputs % 16U == 0U; }
// out[r][o] for rows > 16 from already quantized activations (codes / deltas in wide).
void wide_dense(const Tensor& w, float* out, unsigned rows, hipStream_t s, const WideScratch& wide) {
    namespace q = core::f16_dense_tall::q8a8;
    q::View v{};
    v.weight = w.data; v.codes = wide.codes; v.deltas = wide.deltas; v.out = out;
    v.row_bytes = std::uint32_t(w.row_bytes); v.k_bytes = 0U; v.in = w.inputs; v.count = w.outputs; v.rows = rows;
    v.x_stride = w.inputs; v.out_stride = w.outputs; v.accumulate = 0U;
    if (!q::supported(v)) throw std::runtime_error("q8a8 view not supported");
    if (q::waves_for(rows, w.inputs) == 16U) q::launch_form<16>(v, q::form_for(), s);
    else q::launch_form<8>(v, q::form_for(), s);
}
void wide_quant(const float* x, unsigned inputs, unsigned rows, hipStream_t s, const WideScratch& wide) {
    STRIX_HIP_LAUNCH(Rdna3Layout, ops::a8::quantize_codes_deltas_kernel<<<dim3((inputs / 32U + 7U) / 8U, rows), 256, 0, s>>>(x, inputs, wide.codes, wide.deltas));
}
// ---- IU4 g64 pack (ggml type 200): shared W4A16 core, third dense weight format -----------------------------------------
// FP16 activation rows and F32 gate / up rows of the 16-row windows; non-owning view, the engine Impl owns the allocations.
// rows: their row capacity (16, or the EXACT wide window rounded up to dense_iu4::kWideRows).
struct Iu4Scratch { _Float16* xh = nullptr; float *g = nullptr, *u = nullptr; unsigned rows = 16U; };
constexpr unsigned kIu4Fmt = gguf::type_strix_iu4_g64;
void linear(const Tensor& w, const float* x, float* out, unsigned rows, hipStream_t s, const WideScratch& wide, const Iu4Scratch& iu4);
void linear16(const Tensor& w, const float* x, float* out, unsigned rows, hipStream_t s, const Iu4Scratch& iu4) {
    if (w.fmt == 30U) dispatch_rows<wd::Format::bf16, dl::Epilogue::store>(rows, w, w, x, out, s);
    else if (w.fmt == 8U) dispatch_rows<wd::Format::q8_0, dl::Epilogue::store>(rows, w, w, x, out, s);
    else if (w.fmt == kIu4Fmt) {
        if (!iu4.xh) throw std::runtime_error("iu4 scratch not allocated");
        if (core::dense_iu4::reference_flag()) return core::dense_iu4::reference(w.data, w.inputs, w.outputs, x, out, rows, s);
        core::dense_iu4::linear(w.data, w.inputs, w.outputs, x, iu4.xh, out, rows, s);
    } else throw std::runtime_error("dense projection needs bf16, q8_0 or iu4 weights");
}
// STRIX_DECODE_FUSE (default on; 0 = the separate launches): decode launch fusion, see run_range.
bool decode_fuse() {
    static const bool on = strix::envcfg::flag("STRIX_DECODE_FUSE", true);
    return on;
}
// Decode launch fusion (rows <= 16, one sweep): ready = iu4.xh already holds x prepared by its producer (norm epilogue);
// h16 = the SiLU pass of an IU4 gate / up (no reference flag) also stores out prepared for the next IU4 projection.
void glu16(const Tensor& g, const Tensor& u, const float* x, float* out, unsigned rows, hipStream_t s, const Iu4Scratch& iu4,
           bool ready = false, bool h16 = false) {
    if (g.fmt != u.fmt || g.outputs != u.outputs) throw std::runtime_error("gate/up mismatch");
    if (g.fmt == 30U) dispatch_rows<wd::Format::bf16, dl::Epilogue::silu_mul>(rows, g, u, x, out, s);
    else if (g.fmt == 8U) dispatch_rows<wd::Format::q8_0, dl::Epilogue::silu_mul>(rows, g, u, x, out, s);
    else if (g.fmt == kIu4Fmt) {  // two projections that share one FP16 conversion, then SiLU(gate) * up
        if (!iu4.xh) throw std::runtime_error("iu4 scratch not allocated");
        if (core::dense_iu4::reference_flag()) {
            core::dense_iu4::reference(g.data, g.inputs, g.outputs, x, iu4.g, rows, s);
            core::dense_iu4::reference(u.data, u.inputs, u.outputs, x, iu4.u, rows, s);
            return STRIX_HIP_LAUNCH(Rdna3Layout, ops::glu::swiglu_grid_kernel<<<256, 256, 0, s>>>(iu4.g, iu4.u, out, std::size_t(rows) * g.outputs, ops::glu::NoPreparedStore{}));
        }
        if (!ready) core::dense_iu4::prepare(x, iu4.xh, g.inputs, rows, s);
        if (decode_fuse() && rows <= kMaxRows) {  // gate + up: one projection-group launch (groups take <= 16 rows;
                                                  // EXACT wide windows run each projection on the core's wide grid)
            core::dense_iu4::run_group({{g.data, g.outputs, iu4.g}, {u.data, u.outputs, iu4.u}}, g.inputs, iu4.xh, rows, s);
        } else {
            core::dense_iu4::run(g.data, g.inputs, g.outputs, iu4.xh, iu4.g, rows, s);
            core::dense_iu4::run(u.data, u.inputs, u.outputs, iu4.xh, iu4.u, rows, s);
        }
        if (h16) {  // gate / up have read xh (stream order): it now takes the prepared rows of out
            return STRIX_HIP_LAUNCH(Rdna3Layout, ops::glu::swiglu_grid_kernel<<<256, 256, 0, s>>>(iu4.g, iu4.u, out, std::size_t(rows) * g.outputs,
                                                             core::dense_iu4::prepared_store(iu4.xh)));
        }
        STRIX_HIP_LAUNCH(Rdna3Layout, ops::glu::swiglu_grid_kernel<<<256, 256, 0, s>>>(iu4.g, iu4.u, out, std::size_t(rows) * g.outputs, ops::glu::NoPreparedStore{}));
    } else throw std::runtime_error("gate/up need bf16, q8_0 or iu4");
}
// linear() whose input x may already be prepared in iu4.xh (ready, rows <= 16): an IU4 projection runs on those rows;
// any other projection takes the normal path (an IU4 re-prepare of the same x writes the same bytes).
void linear_ready(const Tensor& w, const float* x, bool ready, float* out, unsigned rows, hipStream_t s, const WideScratch& wide,
                  const Iu4Scratch& iu4) {
    if (ready && rows <= kMaxRows && w.fmt == kIu4Fmt && iu4.xh && !core::dense_iu4::reference_flag())
        return core::dense_iu4::run(w.data, w.inputs, w.outputs, iu4.xh, out, rows, s);
    linear(w, x, out, rows, s, wide, iu4);
}
// Projections of the same prepared rows iu4.xh as ONE launch (decode step plan, strix/decode_projection_group.hpp) when
// every member is an IU4 projection of one input width (rows <= 16, no reference flag, fusion on); otherwise each runs
// as linear_ready(). Same block body and operands per output: same bits.
void group_ready(std::initializer_list<std::pair<const Tensor*, float*>> members, const float* x, bool ready, unsigned rows,
                 hipStream_t s, const WideScratch& wide, const Iu4Scratch& iu4) {
    bool one = ready && decode_fuse() && rows <= kMaxRows && iu4.xh && !core::dense_iu4::reference_flag() &&
               members.size() <= core::dense_iu4::kGroupMax;
    for (const auto& m : members) one = one && m.first->fmt == kIu4Fmt && m.first->inputs == members.begin()->first->inputs;
    if (!one) {
        for (const auto& m : members) linear_ready(*m.first, x, ready, m.second, rows, s, wide, iu4);
        return;
    }
    core::dense_iu4::Member list[core::dense_iu4::kGroupMax]{};
    unsigned n = 0;
    for (const auto& m : members) list[n++] = {m.first->data, m.first->outputs, m.second};
    core::dense_iu4::run_group(list, n, members.begin()->first->inputs, iu4.xh, rows, s);
}
// mlp() of a window of rows <= 16 whose x is already prepared in iu4.xh (norm epilogue): gate / up run on it, and for an
// IU4 gate / up / down the SiLU pass prepares h, so down runs without its own prepare. Same arithmetic as mlp().
void mlp_ready(const Tensor& g, const Tensor& u, const Tensor& d, const float* x, float* h, float* out, unsigned rows, hipStream_t s,
               const WideScratch& wide, const Iu4Scratch& iu4) {
    const bool h16 = g.fmt == kIu4Fmt && d.fmt == kIu4Fmt && !core::dense_iu4::reference_flag();  // glu16's IU4 branch
    glu16(g, u, x, h, rows, s, iu4, true, h16);
    linear_ready(d, h, h16, out, rows, s, wide, iu4);
}
// rows > 16 over IU4 weights: FAST dense-iu4a16-f16-v1 (f16_dense_iu4.hpp), the same opt-in as the Q8_0 wide windows
// (prefill_rows > 16 allocates the wide scratch). The exact reference flag keeps the 16-row sweeps.
core::f16_dense_tall::iu4a16::View wide_iu4_view(const Tensor& w, const float* x, float* out, unsigned rows) {
    core::f16_dense_tall::iu4a16::View v{};
    v.weight = static_cast<const std::uint8_t*>(w.data);
    v.scale = reinterpret_cast<const std::uint16_t*>(v.weight + core::dense_iu4::packed_bytes(w.outputs, w.inputs));
    v.x = x; v.out = out; v.in = w.inputs; v.n = w.outputs; v.count = w.outputs; v.rows = rows; v.out_stride = w.outputs;
    return v;
}
bool wide_iu4_ok(const Tensor& t, const WideScratch& wide, unsigned rows) {
    return wide.codes && t.fmt == kIu4Fmt && !core::dense_iu4::reference_flag() && t.inputs % 128U == 0U && t.outputs % 16U == 0U &&
           std::uint64_t(rows) * t.inputs * 4U < (1ULL << 32U);
}
// STRIX_DENSE_FAST4_EMU = 0 (default) | g32 | g64 | h32 | h64: gate instrument of the planned W4A4 class (core/a4_tiles.hpp):
// every wide IU4 GEMM reads A4-quantised x16 tiles (groups of 32 / 64; h32 / h64 = Hadamard-128 then groups of 32 / 64) through
// the unchanged exact core. Changes the logits, moves no work; not a FAST option (never in a profile or ready set).
int fast4_emu() {
    static const int mode = [] {
        const int m = strix::envcfg::choice("STRIX_DENSE_FAST4_EMU", {"0", "g32", "g64", "h32", "h64"}, 0);
        if (m) std::fprintf(stderr, "qwen35-hip: FAST4 EMULATION dense-a4%s-emu-v1 on the wide IU4 GEMMs (gate instrument)\n",
                            m == 1 ? "g32" : m == 2 ? "g64" : m == 3 ? "h128g32" : "h128g64");
        return m;
    }();
    return mode;
}
// STRIX_DENSE_A4W4 = 0 (default) | 1: the wide IU4 GEMMs of the layers run the shared A4W4 class (core/iu4a4_dense.hpp,
// FAST, contract dense-iu4a4-rot-v1: Hadamard-128 rotated A4 g32 activations x rotated W4 per-128 weights on iu4 WMMA).
// The all-layer arm failed the FAST gate (KL 0.076). STRIX_DENSE_A4W4_LAYERS explicitly enables the
// listed layers. STRIX_DENSE_A4W4=0 disables the class.
bool a4w4_on() {
    static const bool on = [] {
        const char* layers = strix::envcfg::text("STRIX_DENSE_A4W4_LAYERS");
        const bool listed = layers != nullptr && *layers != 0 && std::string_view(layers) != "none";
        const bool v = strix::envcfg::flag("STRIX_DENSE_A4W4", listed);
        if (v) std::fprintf(stderr, "qwen35-hip: FAST class %s on the wide IU4 GEMMs of the selected layers\n",
                            core::iu4a4_dense::kIdentity);
        return v;
    }();
    return on;
}
// STRIX_DENSE_A4W4_LAYERS (with STRIX_DENSE_A4W4=1): the layers whose wide GEMMs take the A4W4 class (core/layer_set.hpp
// grammar, absolute layer numbers; unset = every layer). The other layers keep no rotated copy and run the EXACT path.
core::LayerSet a4w4_layers(unsigned layers) {
    const char* v = strix::envcfg::text("STRIX_DENSE_A4W4_LAYERS");
    return core::parse_layer_set(v == nullptr || *v == 0 ? "!" : v, 0U, layers, "STRIX_DENSE_A4W4_LAYERS");
}
// STRIX_DENSE_NULL=LAYER:POS:ELEM (gate v2 null control, test hook; core/null_perturb.hpp): one FP16 ulp on residual element
// ELEM of the row at absolute position POS before layer LAYER's input norm (layer 0: the embedding row; later layers: the
// residual the fused norm adds the previous MLP output to). Unset = no control (nullptr).
const core::NullSite* dense_null_site(unsigned layers, unsigned width) {
    static const std::optional<core::NullSite> site = [&]() -> std::optional<core::NullSite> {
        const char* v = strix::envcfg::text("STRIX_DENSE_NULL");
        if (v == nullptr || *v == 0) return std::nullopt;
        const auto n = core::parse_null_site(v, layers, width, "STRIX_DENSE_NULL");
        std::fprintf(stderr, "qwen35-hip: gate null control: one FP16 ulp at layer %u pos %llu elem %u (STRIX_DENSE_NULL)\n", n.layer,
                     static_cast<unsigned long long>(n.pos), n.elem);
        return n;
    }();
    return site ? &*site : nullptr;
}
// Legacy environment overrides for the shared BF16 window. The explicit runtime option takes precedence for the tail.
strix::attn::KvBf16Window kv_shadow_window() {
    static const auto p = [] {
        const auto num = [](const char* name, unsigned dflt) {
            const char* v = strix::envcfg::text(name);
            return v == nullptr || *v == 0 ? dflt : unsigned(std::strtoul(v, nullptr, 10));
        };
        strix::attn::KvBf16Window window;
        window.head = num("STRIX_KV8_BF16_HEAD", window.head);
        window.tail = num("STRIX_KV8_BF16_TAIL", window.tail);
        return window;
    }();
    return p;
}
constexpr attn_core::split_decode::Read decode_read(DecodeKv kv) {
    using attn_core::split_decode::Read;
    switch (kv) {
        case DecodeKv::kv8: return Read::kv8;
        case DecodeKv::kv4: return Read::i4;
        case DecodeKv::fp4:
        case DecodeKv::fp4_rne: return Read::fp4;
        case DecodeKv::k8v4: return Read::k8v4;
        case DecodeKv::split:
        case DecodeKv::exact: return Read::bf16;
    }
    return Read::bf16;
}
bool a4_ok(const Tensor& t, const WideScratch& wide) { return t.a4 && wide.a4.codes; }
// out = x W^T in the A4W4 class; quantise = false reuses the activation operand of the previous call (same x, same in).
void a4_linear(const Tensor& w, const float* x, float* out, unsigned rows, hipStream_t s, const WideScratch& wide, bool quantise = true) {
    namespace ad = core::iu4a4_dense;
    ad::Act act = wide.a4;
    act.rows = rows;
    act.in = w.inputs;
    if (quantise) ad::enqueue_quantise(x, w.inputs, act, s);
    ad::enqueue_gemm(ad::Weights{w.a4, w.a4_step, w.inputs, w.outputs}, act, ad::OutCols{out, w.outputs, w.outputs / 16U}, s);
}
template <class Q> struct WithQ { using type = Q; };
template <class K> void with_tile_quantiser(K&& k) {
    namespace a4 = core::a4_tiles;
    switch (fast4_emu()) {
    case 1: k(WithQ<a4::Emu<32U, false>>{}); break;
    case 2: k(WithQ<a4::Emu<64U, false>>{}); break;
    case 3: k(WithQ<a4::Emu<32U, true>>{}); break;
    case 4: k(WithQ<a4::Emu<64U, true>>{}); break;
    default: k(WithQ<core::f16_dense_tall::TileRne>{}); break;
    }
}
void x16_tiles(const float* x, _Float16* xt, unsigned rows, unsigned in, hipStream_t s) {
    with_tile_quantiser([&](auto q) { core::f16_dense_tall::enqueue_x16_tiles<typename decltype(q)::type>(x, xt, rows, in, s); });
}
// x16 form (same bits) where iu4a16::x16_pays; STRIX_DENSE_X16=0 keeps the direct form everywhere (the FAST4 emulation
// needs the tiles: x16 everywhere).
bool wide_iu4_x16(const Tensor& w, const WideScratch& wide, unsigned rows) {
    static const bool on = strix::envcfg::flag("STRIX_DENSE_X16", true);
    return wide.xt && (fast4_emu() != 0 || (on && core::f16_dense_tall::iu4a16::x16_pays(rows, w.inputs, w.outputs)));
}
// xt: the x16 tiles of x already written (enqueue_x16_tiles), or nullptr for the direct form.
void wide_iu4(const Tensor& w, const float* x, float* out, unsigned rows, hipStream_t s, const _Float16* xt = nullptr) {
    if (xt) core::f16_dense_tall::iu4a16::enqueue_x16(wide_iu4_view(w, x, out, rows), xt, s);
    else core::f16_dense_tall::iu4a16::enqueue(wide_iu4_view(w, x, out, rows), s);
}
void linear(const Tensor& w, const float* x, float* out, unsigned rows, hipStream_t s, const WideScratch& wide, const Iu4Scratch& iu4) {
    if (rows > 16U && a4_ok(w, wide)) {
        a4_linear(w, x, out, rows, s, wide);
    } else if (rows > 16U && wide_ok(w, wide)) {
        wide_quant(x, w.inputs, rows, s, wide);
        wide_dense(w, out, rows, s, wide);
    } else if (rows > 16U && wide_iu4_ok(w, wide, rows)) {
        const bool x16 = wide_iu4_x16(w, wide, rows);
        if (x16) x16_tiles(x, wide.xt, rows, w.inputs, s);
        wide_iu4(w, x, out, rows, s, x16 ? wide.xt : nullptr);
    } else if (rows > kMaxRows && w.fmt == kIu4Fmt && rows <= iu4.rows) {  // EXACT wide window: one shared-core call (bitwise)
        linear16(w, x, out, rows, s, iu4);
    } else {  // not a Q8_0 shape the WMMA core takes: exact 16-row sweeps
        core::dense_row_sweeps(rows, [&](unsigned r, unsigned count) {
            linear16(w, x + std::size_t(r) * w.inputs, out + std::size_t(r) * w.outputs, count, s, iu4);
        });
    }
}
void glu(const Tensor& g, const Tensor& u, const float* x, float* out, unsigned rows, hipStream_t s, const WideScratch& wide, const Iu4Scratch& iu4);
void linear(const Tensor& w, const float* x, float* out, unsigned rows, hipStream_t s, const WideScratch& wide, const Iu4Scratch& iu4);
// out = down(SiLU(gate x) * up x). Wide IU4 windows whose down GEMM takes the x16 form get h as x16 tiles straight from the
// SiLU pass (x16_tiles_map2_kernel<ops::glu::NativeUnclamped>: no FP32 h, no separate tile pass; same bits). wide.xt holds the tiles of x
// for gate / up, then (stream order, after up) the tiles of h for down. STRIX_DENSE_GLU_X16=0: glu + linear.
// GLU pair sweep (default; STRIX_DENSE_GLU_PAIR=0 keeps the three launches below): gate and up in ONE x16 GEMM whose
// store writes SiLU(gate) * up as down's x16 tiles (iu4a16::enqueue_glu_x16; same sums, same expression, same bits; no
// FP32 gate / up outputs, no map2 pass). The h tiles go to wide.g (rows * I * 4 bytes >= the tiles' rows * I * 2), since
// wide.xt is still being read. Not under the FAST4 emulation instrument (its quantiser stays in map2).
// SiluMul = ops::glu::NativeUnclamped (same apply, same bits) under the name the pair sweep kernel had before the shared
// operation: the kernel keeps its symbol, so tools/kernel_scratch_known.txt still records it (its scratch is the TC = 16
// tall core's under the CI ROCm 7.2 compiler, like kernel_x16; none under the nodes' ROCm).
struct SiluMul : ops::glu::NativeUnclamped {};
void mlp(const Tensor& g, const Tensor& u, const Tensor& d, const float* x, float* h, float* out, unsigned rows, hipStream_t s,
         const WideScratch& wide, const Iu4Scratch& iu4) {
    static const bool fuse = strix::envcfg::flag("STRIX_DENSE_GLU_X16", true);
    if (rows > 16U && a4_ok(g, wide) && a4_ok(u, wide) && a4_ok(d, wide) && g.inputs == u.inputs && g.outputs == u.outputs &&
        d.inputs == g.outputs && core::iu4a4_dense::map2_supported(d.inputs)) {
        // A4W4: gate and up share one quantised x; SiLU(g) * u is quantised for down in the same pass (no FP32 h).
        a4_linear(g, x, wide.g, rows, s, wide);
        a4_linear(u, x, wide.u, rows, s, wide, false);
        core::iu4a4_dense::Act act = wide.a4;
        act.rows = rows;
        act.in = d.inputs;
        core::iu4a4_dense::enqueue_quantise_map2<ops::glu::NativeUnclamped>(wide.g, wide.u, d.inputs, act, s);
        a4_linear(d, nullptr, out, rows, s, wide, false);
        return;
    }
    static const bool pair = strix::envcfg::flag("STRIX_DENSE_GLU_PAIR", true);
    const bool wide_glu = rows > 16U && !wide_ok(g, wide) && wide_iu4_ok(g, wide, rows) && wide_iu4_ok(u, wide, rows) &&
                          wide_iu4_ok(d, wide, rows) && g.outputs == u.outputs && g.inputs == u.inputs && d.inputs == g.outputs;
    if (fuse && pair && wide_glu && fast4_emu() == 0 && wide_iu4_x16(g, wide, rows) && wide_iu4_x16(d, wide, rows)) {
        namespace iu = core::f16_dense_tall::iu4a16;
        iu::GluView gv{wide_iu4_view(g, x, nullptr, rows), static_cast<const std::uint8_t*>(u.data), nullptr, nullptr};
        gv.h = reinterpret_cast<decltype(gv.h)>(wide.g);
        gv.second_scale = reinterpret_cast<const std::uint16_t*>(gv.second_weight + core::dense_iu4::packed_bytes(u.outputs, u.inputs));
        if (iu::glu_pair_supported(gv)) {
            x16_tiles(x, wide.xt, rows, g.inputs, s);
            iu::enqueue_glu_x16<SiluMul>(gv, wide.xt, s);
            wide_iu4(d, h, out, rows, s, gv.h);  // h is not read by the x16 form
            return;
        }
    }
    if (fuse && rows > 16U && !wide_ok(g, wide) && wide_iu4_ok(g, wide, rows) && wide_iu4_ok(u, wide, rows) && wide_iu4_ok(d, wide, rows) &&
        g.outputs == u.outputs && d.inputs == g.outputs && wide_iu4_x16(d, wide, rows)) {
        const bool x16 = wide_iu4_x16(g, wide, rows);
        if (x16) x16_tiles(x, wide.xt, rows, g.inputs, s);
        wide_iu4(g, x, wide.g, rows, s, x16 ? wide.xt : nullptr);
        wide_iu4(u, x, wide.u, rows, s, x16 ? wide.xt : nullptr);
        with_tile_quantiser([&](auto q) {
            core::f16_dense_tall::enqueue_x16_tiles_map2<ops::glu::NativeUnclamped, typename decltype(q)::type>(wide.g, wide.u, wide.xt, rows, g.outputs, s);
        });
        wide_iu4(d, h, out, rows, s, wide.xt);  // h is not read by the x16 form
        return;
    }
    glu(g, u, x, h, rows, s, wide, iu4);
    linear(d, h, out, rows, s, wide, iu4);
}
void glu(const Tensor& g, const Tensor& u, const float* x, float* out, unsigned rows, hipStream_t s, const WideScratch& wide, const Iu4Scratch& iu4) {
    if (rows > 16U && a4_ok(g, wide) && a4_ok(u, wide) && g.inputs == u.inputs && g.outputs == u.outputs) {
        a4_linear(g, x, wide.g, rows, s, wide);
        a4_linear(u, x, wide.u, rows, s, wide, false);  // gate and up share one quantised x
        STRIX_HIP_LAUNCH(Rdna3Layout, ops::glu::swiglu_grid_kernel<<<1024, 256, 0, s>>>(wide.g, wide.u, out, std::size_t(rows) * g.outputs, ops::glu::NoPreparedStore{}));
    } else if (rows > 16U && wide_ok(g, wide) && wide_ok(u, wide) && g.outputs == u.outputs) {
        wide_quant(x, g.inputs, rows, s, wide);
        wide_dense(g, wide.g, rows, s, wide);
        wide_dense(u, wide.u, rows, s, wide);
        STRIX_HIP_LAUNCH(Rdna3Layout, ops::glu::swiglu_grid_kernel<<<1024, 256, 0, s>>>(wide.g, wide.u, out, std::size_t(rows) * g.outputs, ops::glu::NoPreparedStore{}));
    } else if (rows > 16U && wide_iu4_ok(g, wide, rows) && wide_iu4_ok(u, wide, rows) && g.outputs == u.outputs) {
        const bool x16 = wide_iu4_x16(g, wide, rows);  // gate and up share one tile pass of x
        if (x16) x16_tiles(x, wide.xt, rows, g.inputs, s);
        wide_iu4(g, x, wide.g, rows, s, x16 ? wide.xt : nullptr);
        wide_iu4(u, x, wide.u, rows, s, x16 ? wide.xt : nullptr);
        STRIX_HIP_LAUNCH(Rdna3Layout, ops::glu::swiglu_grid_kernel<<<1024, 256, 0, s>>>(wide.g, wide.u, out, std::size_t(rows) * g.outputs, ops::glu::NoPreparedStore{}));
    } else if (rows > kMaxRows && g.fmt == kIu4Fmt && u.fmt == kIu4Fmt && rows <= iu4.rows) {  // EXACT wide window (bitwise)
        glu16(g, u, x, out, rows, s, iu4);
    } else {
        core::dense_row_sweeps(rows, [&](unsigned r, unsigned count) {
            glu16(g, u, x + std::size_t(r) * g.inputs, out + std::size_t(r) * g.outputs, count, s, iu4);
        });
    }
}
void rmsnorm(const float* x, const Tensor& gain, unsigned n, float eps, float* y, unsigned rows, hipStream_t s) {
    STRIX_HIP_LAUNCH(Rdna3Layout, ops::norm::rmsnorm_kernel<NormTraits, 256><<<rows, 256, 0, s>>>(x, reinterpret_cast<const float*>(gain.data), 0, n, eps, y));
}
// Decode launch fusion through the shared norm core: res != nullptr = x += res first (the residual add of the previous
// block); xh != nullptr = also the prepared FP16 rows of y for the following IU4 projections (rows <= 16).
void rmsnorm_fused(float* x, const float* res, const Tensor& gain, unsigned n, float eps, float* y, unsigned rows, _Float16* xh,
                   hipStream_t s) {
    const float* w = reinterpret_cast<const float*>(gain.data);
    if (!res && !xh) return rmsnorm(x, gain, n, eps, y, rows, s);
    if (!xh) return STRIX_HIP_LAUNCH(Rdna3Layout, ops::norm::rmsnorm_fused_kernel<NormTraits, 256, true><<<rows, 256, 0, s>>>(x, res, w, 0, n, eps, y, ops::norm::NoStore{}));
    const auto st = core::dense_iu4::prepared_store(xh);
    if (res) STRIX_HIP_LAUNCH(Rdna3Layout, ops::norm::rmsnorm_fused_kernel<NormTraits, 256, true><<<rows, 256, 0, s>>>(x, res, w, 0, n, eps, y, st));
    else STRIX_HIP_LAUNCH(Rdna3Layout, ops::norm::rmsnorm_fused_kernel<NormTraits, 256, false><<<rows, 256, 0, s>>>(x, nullptr, w, 0, n, eps, y, st));
}

// Exact TP joins / split argmax: shared HIP core (src/core/tp_join.hpp).
using core::tp_join::tp_join_kernel;
using core::tp_join::tp_join16_kernel;
using core::tp_join::tp_draft_map_kernel;
using core::tp_join::tp_select_kernel;
using core::tp_join::tp_pick_kernel;
using core::tp_join::tp_pick_join_kernel;

}  // namespace

struct HipEngine::Impl {
    HipEngineOptions opt;
    WideScratch wide;
    Iu4Scratch iu4;  // IU4 dense weights: FP16 activations + F32 gate/up windows of kMaxRows rows
    Config cfg;
    hipStream_t stream = nullptr;
    unsigned H = 0, V = 0, D = 0, QW = 0, KW = 0, I = 0, GV = 0, GC = 0, GH = 0;
    Tensor embd, onorm, head;
    std::vector<Layer> L;
    std::vector<unsigned> gdn_index;  // layer -> index among the OWNED GDN layers (or ~0u: attention / another rank's layer)
    unsigned n_gdn = 0;               // owned GDN layers: state, backup, conv and raw slices are sized by it
    std::size_t sb = 0, cb = 0;       // GDN matrix bytes / conv bytes per layer
    std::size_t pass_weight_bytes = 0, kv_pos_bytes = 0, mtp_bytes = 0;
    core::RecurrentSlotStoreHip lone_state;
    float *gdn_all = nullptr, *bak_state = nullptr;  // views; committed and target roles live in gdn_buf
    core::WindowStateBuffers<float> gdn_buf;
    std::uint16_t *conv_all = nullptr, *bak_conv = nullptr;
    float *raw_qkv = nullptr, *raw_beta = nullptr, *raw_gate = nullptr, *core_r = nullptr;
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
    unsigned committed = 0, pending = 0;
    struct SlotAllocation {
        void operator()(std::byte* ptr) const noexcept { (void)hipFree(ptr); }
    };
    static constexpr unsigned kKvBlockRows = 64;
    using SlotStorage = std::unique_ptr<std::byte, SlotAllocation>;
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
    };
    // Lengths, batch layout (row offset, first position), the staged window and its per-group commit: the shared book.
    using SlotGroup = session::SlotBook::Group;
    // Attention run of an MTP pass: rows [row0, row0 + rows) at positions pos .. pos + rows - 1 of one MTP cache.
    struct AttnRun {
        unsigned row0 = 0, rows = 0, pos = 0;
        std::uint16_t *k = nullptr, *v = nullptr;
    };
    session::KvBlockPool<SlotStorage> slot_kv;
    std::vector<Slot> slots;
    session::SlotBook book;
    HipRowsOut slot_out;
    unsigned score_rows = 0, score_first = 0;
    std::array<unsigned, kMaxRows> score_prompt_ends{};
    unsigned score_prompt_count = 0;
    // MTP round on packed slots (mtp_slot_rows): the lone MTP cache pointers (restored before MtpData frees them), the
    // round's device ids, their pinned read and the staged hidden inputs of one pass.
    std::uint16_t *mtp_home_k = nullptr, *mtp_home_v = nullptr;
    int* round_feed = nullptr;
    std::uint32_t* round_host = nullptr;
    float* mtp_hin = nullptr;
    unsigned own_begin = 0, own_end = 0;  // owned layer range (HipEngineOptions::layer_begin / layer_end)
    unsigned stage_begin = 0, stage_end = 0;  // prefill stage range inside the owned one (set_stage; default = owned)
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
    bool split_on() const { return opt.decode_kv != DecodeKv::exact && split_ws != nullptr && !tp.on; }
    bool wide_flash(unsigned n) const {
        static const bool off = strix::envcfg::choice("STRIX_Q35_WIDE_ATTN", {"flash", "decode"}, 0) == 1;
        return n > kMaxRows && vt_stride && !off;
    }

    unsigned slot_group_rows() const { return opt.slot_group_rows; }
    unsigned scratch_rows() const { return std::max({kMaxRows, opt.prefill_rows, slot_group_rows()}); }

    // MTP layer (load_mtp): own tensors, own bf16 KV (max_positions), own scratch; the trunk's embedding / lm_head are shared.
    struct MtpData {
        bool ok = false;
        Layer blk;
        Tensor enorm, hnorm, shnorm, eh;
        float *tA = nullptr, *tB = nullptr, *cat = nullptr, *mx = nullptr, *mxn = nullptr, *hpost = nullptr, *mlogits = nullptr;
        int *ids = nullptr, *top = nullptr;
        int* feed = nullptr;                 // device-fed chain: HipEngine::kMtpFeedSlots picked ids
        std::uint32_t* feed_host = nullptr;  // pinned staging of mtp_feed_read
        ~MtpData() {
            auto fr = [](auto* p) { if (p) (void)hipFree(p); };
            for (Tensor* t : {&blk.attn_norm, &blk.post_norm, &blk.gate, &blk.up, &blk.down, &blk.q, &blk.k, &blk.v, &blk.o, &blk.qnorm,
                              &blk.knorm, &enorm, &hnorm, &shnorm, &eh}) fr(t->data);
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
        std::vector<Tensor> b;  // [out][rank] x rank scale: one per pass 1..T-1 (core) or one (coda)
    };
    struct LoopLayer {
        std::vector<LoopLora> lora;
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
        std::vector<std::vector<Layer>> pass_layers;  // [pass - 1][layer - first]: weights of L, own state
        float *anchor = nullptr, *m_prev = nullptr, *ns = nullptr, *na = nullptr, *ta = nullptr, *t = nullptr,
              *delta = nullptr, *site = nullptr, *g = nullptr, *u = nullptr;
        std::uint8_t* think_dev = nullptr;
        std::uint8_t* think_host = nullptr;  // pinned, rows of the window
        std::vector<std::pair<void*, std::size_t>> state;  // per-pass KV / GDN allocations (zeroed by reset)
        std::vector<void*> owned;                          // every other allocation of the loop
        std::uint64_t adapter_bytes = 0, state_bytes = 0;
        ~LoopData() {
            for (auto& [p, bytes] : state) { (void)bytes; (void)hipFree(p); }
            for (auto* p : owned) (void)hipFree(p);
            if (think_host) (void)hipHostFree(think_host);
        }
    } lp;

    ~Impl() {
        if (stream) (void)hipStreamSynchronize(stream);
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
        fr(fws); fr(ffail); fr(split_ws); fr(kv8_fail);
        for (auto* p : {core_r, x, xn, qkv, z, beta, gate, core, proj, q_in, kk, vv,
                        qn, ctx, gu, logits, wide_logits}) fr(p);
        fr(d_ids); fr(d_arg);
        fr(dhead); fr(d_dmap);
        fr(wide.codes); fr(wide.deltas); fr(wide.g); fr(wide.u); fr(wide.xt);
        fr(wide.a4.codes); fr(wide.a4.u); fr(wide.a4.base);
        fr(iu4.xh); fr(iu4.g); fr(iu4.u);
        for (auto& y : L) { fr(y.tqkv.data); fr(y.tz.data); fr(y.tconv); fr(y.tdt); fr(y.ta); }
        for (auto* j : {&tp.core, &tp.ctx, &tp.hid, &tp.mlp, &tp.head}) { fr(j->base); fr(j->stride); }
        fr(tp.sel_vh); fr(tp.slots); fr(tp.picks); fr(tp.bfull); fr(tp.afull); fr(tp.hslots); fr(tp.didx);
        if (stream) (void)hipStreamDestroy(stream);
    }

    template <class T> static void alloc0(T** p, std::size_t bytes) {
        if (bytes == 0) { *p = nullptr; return; }  // e.g. no GDN layer in this rank's range
        HK(hipMalloc(p, bytes));
        HK(hipMemset(*p, 0, bytes));
    }

    // STRIX_DENSE_A4W4: activation operand of one window (rows x maxin) and the rotated copy of every wide-eligible IU4
    // layer projection (requantised on the device from the resident g64 pack; the pack stays for decode / exact paths).
    void load_a4(unsigned rows, unsigned maxin) {
        namespace ad = core::iu4a4_dense;
        alloc0(&wide.a4.codes, ad::act_code_bytes(rows, maxin));
        alloc0(&wide.a4.u, ad::act_u_bytes(rows, maxin));
        alloc0(&wide.a4.base, ad::act_base_bytes(rows));
        const auto t0 = std::chrono::steady_clock::now();
        std::size_t bytes = 0;
        unsigned count = 0;
        const core::LayerSet on = a4w4_layers(cfg.layers);
        for (unsigned l = own_begin; l < own_end; ++l) {
            if (!on.test(l)) continue;
            for (Tensor* t : {&L[l].gate, &L[l].up, &L[l].down, &L[l].qkv, &L[l].z, &L[l].out, &L[l].q, &L[l].k, &L[l].v, &L[l].o}) {
                if (!t->data || t->fmt != kIu4Fmt || !ad::supported(t->inputs, t->outputs)) continue;
                HK(hipMalloc(&t->a4, ad::weight_code_bytes(t->inputs, t->outputs)));
                HK(hipMalloc(&t->a4_step, ad::weight_step_bytes(t->inputs, t->outputs)));
                const auto* scale = reinterpret_cast<const std::uint16_t*>(t->data + core::dense_iu4::packed_bytes(t->outputs, t->inputs));
                ad::enqueue_requantise(t->data, scale, t->inputs, t->outputs, t->a4, t->a4_step, nullptr);
                HK(hipGetLastError());
                bytes += ad::weight_code_bytes(t->inputs, t->outputs) + ad::weight_step_bytes(t->inputs, t->outputs);
                ++count;
            }
        }
        HK(hipDeviceSynchronize());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "qwen35-hip: A4W4 rotated weights: %u tensors in %u layers, %.2f GiB, %.0f ms\n", count, on.count(),
                     double(bytes) / double(1ULL << 30), ms);
    }

    void load(const std::string& path) {
        Loader loader(path);
        cfg = qwen35::validate(loader.info(), opt.max_positions);
        qwen35::validate_backend(cfg, opt.max_positions);
        H = cfg.hidden;
        V = unsigned(loader.find("token_embd")->dimensions.at(1));
        D = cfg.head_dim; QW = cfg.heads * D; KW = cfg.kv_heads * D; I = cfg.intermediate;
        GV = cfg.gdn_v_width(); GC = cfg.gdn_conv_channels(); GH = cfg.gdn_value_heads;
        if (D != 256U) throw std::runtime_error("only head_dim 256 is instantiated");
        own_begin = opt.layer_begin;
        own_end = opt.layer_end ? opt.layer_end : cfg.layers;
        if (own_begin >= own_end || own_end > cfg.layers) throw std::invalid_argument("owned layer range must be 0 <= begin < end <= layers");
        stage_begin = own_begin; stage_end = own_end;
        HK(hipStreamCreate(&stream));
        if (own_begin == 0U) embd = loader.load("token_embd");
        if (own_end == cfg.layers) { onorm = loader.load("output_norm"); head = loader.load("output"); }
        L.assign(cfg.layers, Layer{});
        {  // GDN state only for this rank's layers (strix/owned_layer_ordinals.hpp)
            auto gdn = owned_layer_ordinals(cfg.layers, own_begin, own_end,
                                            [&](std::uint32_t l) { return cfg.kind(l) == LayerKind::gated_delta_net; });
            gdn_index = std::move(gdn.ordinal);
            n_gdn = gdn.count;
        }
        sb = std::size_t(GH) * cfg.gdn_key_dim * cfg.gdn_value_dim * 4U;
        cb = std::size_t(GC) * cfg.gdn_conv_kernel * 2U;
        const session::RecurrentStateShape gdn_shape{n_gdn, std::uint64_t{GH} * cfg.gdn_key_dim * cfg.gdn_value_dim,
                                                     GC, cfg.gdn_conv_kernel, GH};
        const session::RecurrentStateFormat gdn_format{.matrix_spare = true, .conv_bytes = sizeof(std::uint16_t),
                                                       .conv_backup = true, .replay_rows = kMaxRows};
        const session::RecurrentSlotLayout gdn_layout(gdn_shape, gdn_format, 1U, session::SlotPlacement::slot_major);
        if (n_gdn != 0U && (gdn_layout.layer_bytes(session::RecurrentPiece::matrix) != sb ||
                            gdn_layout.layer_bytes(session::RecurrentPiece::conv) != cb))
            throw std::logic_error("GDN state layout differs from the kernels' layer stride");
        lone_state = core::RecurrentSlotStoreHip(gdn_layout);
        const auto recurrent = lone_state.lane<float, std::uint16_t, float>(0U);
        gdn_all = recurrent.matrix;
        bak_state = recurrent.matrix_spare;
        conv_all = recurrent.conv;
        bak_conv = recurrent.conv_backup;
        raw_qkv = recurrent.replay_qkv;
        raw_beta = recurrent.replay_beta;
        raw_gate = recurrent.replay_gate;
        gdn_buf = core::WindowStateBuffers<float>(gdn_all, bak_state);
        for (unsigned l = 0; l < cfg.layers; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            auto& y = L[l];
            if (l < own_begin || l >= own_end) continue;  // another rank's layer: no weights, KV or state used here
            y.attn_norm = loader.load(b + "attn_norm");
            y.post_norm = loader.load(b + "post_attention_norm");
            y.gate = loader.load(b + "ffn_gate");
            y.up = loader.load(b + "ffn_up");
            y.down = loader.load(b + "ffn_down");
            if (gdn_index[l] != ~0U) {
                y.qkv = loader.load(b + "attn_qkv");
                y.z = loader.load(b + "attn_gate");
                y.beta = loader.load(b + "ssm_beta");
                y.alpha = loader.load(b + "ssm_alpha");
                y.conv = loader.load(b + "ssm_conv1d");
                y.dt = loader.load(b + "ssm_dt");
                y.a = loader.load(b + "ssm_a");
                y.snorm = loader.load(b + "ssm_norm");
                y.out = loader.load(b + "ssm_out");
                for (const Tensor* t : {&y.conv, &y.dt, &y.a, &y.snorm})
                    if (t->fmt != 0U) throw std::runtime_error("GDN small tensors must be F32");
                y.gdn_state = gdn_all + std::size_t(gdn_index[l]) * sb / 4U;
                y.conv_state = conv_all + std::size_t(gdn_index[l]) * cb / 2U;
            } else {
                y.q = loader.load(b + "attn_q");
                y.k = loader.load(b + "attn_k");
                y.v = loader.load(b + "attn_v");
                y.o = loader.load(b + "attn_output");
                y.qnorm = loader.load(b + "attn_q_norm");
                y.knorm = loader.load(b + "attn_k_norm");
                const std::size_t kb = std::size_t(opt.max_positions) * KW * 2U;
                alloc0(&y.k_cache, kb);
                alloc0(&y.v_cache, kb);
                kv_pos_bytes += 2U * KW * 2U;
                if (decode_kv_shadow(opt.decode_kv)) {
                    namespace cs = strix::attn::cache_shadow;
                    const auto form = attn_core::split_decode::shadow_form(decode_read(opt.decode_kv));
                    const std::size_t rows = opt.max_positions, scales = rows * (KW / cs::group) * sizeof(std::uint16_t);
                    alloc0(&y.k8, rows * cs::code_bytes(cs::plane_form(form, false), KW));
                    alloc0(&y.v8, rows * cs::code_bytes(cs::plane_form(form, true), KW));
                    alloc0(&y.k8_scale, scales);
                    alloc0(&y.v8_scale, scales);
                    kv_pos_bytes += cs::shadow_bytes(form, 1U, KW);
                }
            }
        }
        loader.ready(opt.quiet);
        pass_weight_bytes = loader.total() - embd.bytes;
        if (opt.decode_kv != DecodeKv::exact) {  // the split-K walk is instantiated for Dim 256, GQA group 6
            if (D != 256U || cfg.heads != 6U * cfg.kv_heads)
                throw std::invalid_argument("decode_kv split / kv8: the shared split-K decode is built for head_dim 256 and 6 "
                                            "query heads per KV head (this model: head_dim " + std::to_string(D) + ", " +
                                            std::to_string(cfg.heads) + " / " + std::to_string(cfg.kv_heads) + ")");
            alloc0(&split_ws, attn_core::split_decode::scratch_floats<256, 6, kSplitTile>(kMaxRows, cfg.kv_heads,
                                                                                         opt.max_positions) * 4U);
            alloc0(&kv8_fail, 4U);
        }
        if (!opt.quiet)
            std::printf("loaded %.2f GiB (layers %u, hidden %u, vocab %u, GDN layers %u)\n", double(loader.total()) / double(1ULL << 30),
                        cfg.layers, H, V, n_gdn);
        {  // EXACT wide windows only over IU4 large dense projections (qwen35::resolve_prefill_rows)
            const Tensor* other = nullptr;
            const auto note = [&](const Tensor& t) { if (!other && t.data && t.fmt != kIu4Fmt) other = &t; };
            for (unsigned l = own_begin; l < own_end; ++l) {
                const auto& y = L[l];
                for (const Tensor* t : {&y.gate, &y.up, &y.down, &y.qkv, &y.z, &y.out, &y.q, &y.k, &y.v, &y.o}) note(*t);
            }
            note(head);
            const unsigned requested = opt.prefill_rows;
            opt.prefill_rows = qwen35::resolve_prefill_rows(requested, opt.wide_exact, other == nullptr);
            if (!opt.wide_exact || opt.decode_kv != DecodeKv::exact || other != nullptr ||
                opt.slot_group_rows <= kMaxRows)
                opt.slot_group_rows = 0;
            if (!opt.quiet && opt.prefill_rows != requested)
                std::printf("prefill windows: %u -> %u rows (EXACT wide windows need IU4 dense projections; a format %u tensor is loaded)\n",
                            requested, opt.prefill_rows, other->fmt);
        }
        const unsigned RS = scratch_rows();
        auto fm = [&](float** p, std::size_t n) { alloc0(p, n * RS * 4U); };
        fm(&x, H); fm(&xn, H); fm(&qkv, GC); fm(&z, GV); fm(&beta, GH); fm(&gate, GH); fm(&core, GV); fm(&proj, H);
        fm(&q_in, 2U * QW); fm(&kk, KW); fm(&vv, KW); fm(&qn, QW); fm(&ctx, QW); fm(&gu, I); alloc0(&logits, std::size_t(V) * kMaxRows * 4U);
        fm(&core_r, GV);
        alloc0(&d_ids, RS * 4U);
        // EXACT wide windows (opt.wide_exact): no FAST scratch, so the dense projections take the exact core (one Grid2 call
        // per window over IU4, 16-row sweeps otherwise) and attention the exact decode form (no V^T / flash workspace).
        if (RS > kMaxRows && !opt.wide_exact) {
            std::size_t maxin = std::max<std::size_t>(H, I);
            alloc0(&wide.codes, std::size_t(RS) * maxin);
            alloc0(&wide.deltas, std::size_t(RS) * (maxin / 32U) * 4U);
            alloc0(&wide.g, std::size_t(RS) * I * 4U);
            alloc0(&wide.u, std::size_t(RS) * I * 4U);
            alloc0(&wide.xt, core::f16_dense_tall::x16_bytes(RS, unsigned(maxin)));
            if (a4w4_on()) load_a4(RS, unsigned(maxin));
            // flash attention of the wide windows: geometry the shared adapter is instantiated for (Dim 256, GQA group 6)
            if (D == 256U && cfg.heads == 6U * cfg.kv_heads) {
                vt_stride = (opt.max_positions + 15U) / 16U * 16U;
                for (unsigned l = own_begin; l < own_end; ++l)
                    if (gdn_index[l] == ~0U) alloc0(&L[l].v_t, std::size_t(KW) * vt_stride * 2U);
                fws_floats = attn_core::dense::workspace_floats(RS, cfg.heads, D, 4U);
                alloc0(&fws, fws_floats * 4U);
                alloc0(&ffail, 4U);
            }
        }
        {  // IU4 dense weights; sized for the widest dense input / gate-up output of a kMaxRows window (~3 MB), or of the
           // EXACT wide window rounded up to the core's row block (512 rows: ~89 MB)
            const std::size_t IR = opt.wide_exact && RS > kMaxRows ? core::dense_iu4::wide_xh_rows(RS) : kMaxRows;
            iu4.rows = unsigned(IR);
            alloc0(&iu4.xh, IR * std::max<std::size_t>(H, I) * sizeof(_Float16));
            alloc0(&iu4.g, IR * I * 4U);
            alloc0(&iu4.u, IR * I * 4U);
        }
        alloc0(&d_arg, kMaxRows * 4U);
        pick.init();
    }

    void reset_state() {
        HK(hipMemsetAsync(gdn_buf.committed(), 0, sb * n_gdn, stream));
        HK(hipMemsetAsync(conv_all, 0, cb * n_gdn, stream));
        for (auto& [p, bytes] : lp.state) HK(hipMemsetAsync(p, 0, bytes, stream));  // looped depth: per-pass state
        lp.think.inside = false;
        committed = pending = 0;
        HK(hipStreamSynchronize(stream));
    }

    // Every GDN layer's matrix = its slice of the committed buffer (after load and after each role swap).
    void point_gdn_layers() {
        for (unsigned l = 0; l < cfg.layers; ++l)
            if (gdn_index[l] != ~0U) L[l].gdn_state = gdn_buf.committed_at(std::size_t(gdn_index[l]) * sb / 4U);
    }

    // Partial accept / discard: the window wrote its GDN state to the spare buffer, so the committed buffer still holds the
    // pre-window state (no restore copy). Restore the conv history (updated in place) and replay the first k rows (k may be 0).
    void rollback(unsigned k) {
        HK(hipMemcpyAsync(conv_all, bak_conv, cb * n_gdn, hipMemcpyDeviceToDevice, stream));
        if (k == 0U) return;
        for (unsigned l = 0; l < cfg.layers; ++l) {
            if (gdn_index[l] == ~0U) continue;
            const std::size_t gi = gdn_index[l];
            auto& y = L[l];
            HipGdnDimsStep g{};
            g.qkv = raw_qkv + gi * kMaxRows * GC; g.beta = raw_beta + gi * kMaxRows * GH; g.gate = raw_gate + gi * kMaxRows * GH;
            g.core = core_r; g.matrix = y.gdn_state; g.z = z;
            g.conv_state = y.conv_state; g.conv = y.conv.data; g.dt = y.dt.data; g.a = y.a.data; g.norm = y.snorm.data;
            g.small_type = 0; g.key_heads = cfg.gdn_key_heads; g.value_heads = GH; g.head_dim = cfg.gdn_key_dim;
            g.kernel = cfg.gdn_conv_kernel; g.rows = k; g.qk_epsilon = 1e-6F; g.rms_epsilon = cfg.rms_eps;
            g.norm_kind = HipGdnGatedNorm::swish;
            if (tp.on) tp_dims(y, g);
            hip_gdn_decode_step_dims(g, stream);
        }
    }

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
        // Split MTP drafter (STRIX_TP_SPLIT_DRAFT): the MTP layer and the draft head by the trunk's shares + split argmax.
        bool split_draft = false;
        int* didx = nullptr;  // kMaxRows: joined subset argmax (compact column) before the id map
        std::vector<double> rates;
        std::uint64_t gathers = 0;
        std::string receipt;
    } tp;

    void tp_dims(const Layer& y, HipGdnDimsStep& g) const {
        g.conv = y.tconv; g.dt = y.tdt; g.a = y.ta;
        g.key_heads = tp.nk; g.value_heads = tp.gh;
    }
    float* tp_slot() const { return tp.slots + std::size_t(tp.rank) * tp.slot_floats; }
    void tp_gather(float* slots, unsigned slot_floats, std::size_t bytes) {
        strix::xport::tp_join_exec::swap(tp.gather, stream, slots, std::size_t(slot_floats) * 4U, bytes, tp.gathers);
    }
    // All-gather of the slots' first rows x maxw words, then out[rows][cols] = the joined rows.
    void tp_join(const TpJoin& j, unsigned rows, float* out) {
        strix::xport::tp_join_exec::join_map(tp.gather, stream, tp.slots, tp.slot_floats, j.base, j.stride, j.maxw, j.cols, rows, out, tp.gathers);
    }
    // Columns [first, first + count) of IU4 w with the one-rank row sweeps and FP16 conversion (as linear16).
    void tp_cols(const Tensor& w, const float* xin, unsigned first, unsigned count, float* out, unsigned out_stride, unsigned rows) {
        core::dense_row_sweeps(rows, [&](unsigned r, unsigned m) {
            core::dense_iu4::prepare(xin + std::size_t(r) * w.inputs, iu4.xh, w.inputs, m, stream);
            core::dense_iu4::run_cols(w.data, w.inputs, w.outputs, first, count, iu4.xh, out + std::size_t(r) * out_stride, out_stride,
                                      m, stream);
        });
    }
    // Join that feeds an IU4 GEMV only. FP16 mode: convert this rank's slot with prepare's elementwise kernel, gather
    // halves (half the bytes), join into iu4.xh in prepare's placement; returns true (xh holds the rows, `out` untouched).
    // Otherwise the FP32 join into `out`; returns false.
    bool tp_join_x(const TpJoin& j, unsigned rows, float* out) {
        if (!tp.f16) {
            tp_join(j, rows, out);
            return false;
        }
        strix::xport::tp_join_exec::join_map_f16(tp.gather, stream, tp_slot(), tp.hslots, tp.rank, tp.slot_floats, j.base, j.stride, j.maxw, j.cols, rows, iu4.xh,
                                          tp.gathers);
        return true;
    }
    // tp_cols, or (xh_ready) the same run_cols sweeps on the joined activation rows (sweep r reads xh + r * K: the
    // prepare placement permutes inside aligned 8-word groups and K % 8 == 0, so the offset rows are prepare's rows).
    void tp_cols_x(const Tensor& w, const float* xin, bool xh_ready, unsigned first, unsigned count, float* out, unsigned out_stride,
                   unsigned rows) {
        if (!xh_ready) return tp_cols(w, xin, first, count, out, out_stride, rows);
        core::dense_row_sweeps(rows, [&](unsigned r, unsigned m) {
            core::dense_iu4::run_cols(w.data, w.inputs, w.outputs, first, count, iu4.xh + std::size_t(r) * w.inputs,
                                      out + std::size_t(r) * out_stride, out_stride, m, stream);
        });
    }
    // silu(gate) * up of the mlp share into out [rows][gun] (as glu16). xh_ready: xin's rows are already prepared in
    // iu4.xh (the norm's epilogue, prepare's placement: sweep r reads xh + r * H), so no prepare runs.
    void tp_gate_up(const Tensor& g, const Tensor& u, const float* xin, float* out, unsigned rows, bool xh_ready = false) {
        core::dense_row_sweeps(rows, [&](unsigned r, unsigned m) {
            const _Float16* xh = iu4.xh;
            if (xh_ready) xh += std::size_t(r) * H;
            else core::dense_iu4::prepare(xin + std::size_t(r) * H, iu4.xh, H, m, stream);
            core::dense_iu4::run_cols(g.data, H, I, tp.gu0, tp.gun, xh, iu4.g, tp.gun, m, stream);
            core::dense_iu4::run_cols(u.data, H, I, tp.gu0, tp.gun, xh, iu4.u, tp.gun, m, stream);
            STRIX_HIP_LAUNCH(Rdna3Layout, ops::glu::swiglu_grid_kernel<<<256, 256, 0, stream>>>(iu4.g, iu4.u, out + std::size_t(r) * tp.gun, std::size_t(m) * tp.gun, ops::glu::NoPreparedStore{}));
        });
    }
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
    void tp_part(const Tensor& w, const float* x, unsigned first, unsigned count, float* out, unsigned rows) {
        if (w.fmt == kIu4Fmt) tp_cols(w, x, first, count, out, count, rows);
        else linear(tp_sub(w, first, count), x, out, rows, stream, wide, iu4);
    }
    void tp_part_gate_up(const Tensor& g, const Tensor& u, const float* x, float* out, unsigned rows) {
        if (g.fmt == kIu4Fmt) tp_gate_up(g, u, x, out, rows);
        else glu(tp_sub(g, tp.gu0, tp.gun), tp_sub(u, tp.gu0, tp.gun), x, out, rows, stream, wide, iu4);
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
    // IU4 pack of the columns `segs` of w in local order: the same 128-byte tiles (16 columns x 16 k, K-major) and scale
    // rows as the full pack, so every column's arithmetic is the full pack's (the kernel addresses tiles by N).
    Tensor tp_repack(const Tensor& w, const std::vector<strix::pair::tp::Segment>& segs) {
        const unsigned K = w.inputs, N = w.outputs, Nl = strix::pair::tp::width(segs);
        Tensor t;
        t.inputs = K; t.outputs = Nl; t.fmt = w.fmt;
        t.bytes = core::dense_iu4::tensor_bytes(Nl, K);
        alloc0(&t.data, t.bytes);
        const std::size_t sp = std::size_t(N / 16U) * 128U, dp = std::size_t(Nl / 16U) * 128U, g = K / 64U;
        const std::uint8_t* ws = w.data + core::dense_iu4::packed_bytes(N, K);
        std::uint8_t* wd = t.data + core::dense_iu4::packed_bytes(Nl, K);
        unsigned at = 0;
        for (const auto& s : segs) {
            if (s.global % 16U || s.count % 16U) throw std::invalid_argument("tp repack: column runs must be whole 16-column tiles");
            HK(hipMemcpy2DAsync(t.data + std::size_t(at / 16U) * 128U, dp, w.data + std::size_t(s.global / 16U) * 128U, sp,
                                std::size_t(s.count / 16U) * 128U, K / 16U, hipMemcpyDeviceToDevice, stream));
            HK(hipMemcpyAsync(wd + std::size_t(at) * g * 2U, ws + std::size_t(s.global) * g * 2U, std::size_t(s.count) * g * 2U,
                              hipMemcpyDeviceToDevice, stream));
            at += s.count;
        }
        return t;
    }
    // Rows of `row_bytes` of src for the units of segs, in local order, packed at dst.
    void tp_rows(void* dst, const void* src, const std::vector<strix::pair::tp::Segment>& segs, std::size_t row_bytes) {
        std::size_t at = 0;
        for (const auto& s : segs) {
            HK(hipMemcpyAsync(static_cast<std::uint8_t*>(dst) + at, static_cast<const std::uint8_t*>(src) + s.global * row_bytes,
                              s.count * row_bytes, hipMemcpyDeviceToDevice, stream));
            at += s.count * row_bytes;
        }
    }

    void enable_tp(unsigned rank, const std::vector<double>& rates, HipEngine::TpGather gather, bool full_logits) {
        namespace ptp = strix::pair::tp;
        const unsigned R = unsigned(rates.size());
        if (tp.on) throw std::logic_error("enable_tp: already on");
        if (lp.on) throw std::logic_error("enable_tp: the looped depth runs one rank");
        if (R < 1U || rank >= R || !gather.fn) throw std::invalid_argument("enable_tp: rank must be < ranks and the gather set");
        if (pending || own_begin != 0U || own_end != cfg.layers) throw std::invalid_argument("enable_tp: whole model on this rank, no pending window");
        if (core::dense_iu4::reference_flag() || !iu4.xh) throw std::invalid_argument("enable_tp: needs IU4 weights on the exact core");
        for (const auto& y : L)
            for (const Tensor* t : {&y.gate, &y.up, &y.down, &y.qkv, &y.z, &y.out, &y.q, &y.k, &y.v, &y.o})
                if (t->data && t->fmt != kIu4Fmt) throw std::invalid_argument("enable_tp: every trunk projection must be IU4");
        const unsigned KH = cfg.gdn_key_heads, kd = cfg.gdn_key_dim, vd = GH ? GV / GH : 0U, G = cfg.heads / cfg.kv_heads;
        if (n_gdn && (GH % KH || GC != 2U * KH * kd + GV)) throw std::runtime_error("enable_tp: GDN channels are not q | k | v by heads");
        if (cfg.heads % cfg.kv_heads || QW != cfg.heads * D || KW != cfg.kv_heads * D || H % 64U || I % 64U)
            throw std::runtime_error("enable_tp: attention / trunk shapes outside the split rules");
        const auto keys = ptp::split_units(KH, rates), kvs = ptp::split_units(cfg.kv_heads, rates);
        const auto hs = ptp::split_units(H / 64U, rates), ms = ptp::split_units(I / 64U, rates);
        const auto hc = ptp::head_columns(head.fmt == kIu4Fmt, V, rates);  // replicated: every rank owns [0, V)
        tp.head_split = hc.split;
        for (unsigned q = 0; q < R; ++q)
            if (!keys[q].size() || !kvs[q].size()) throw std::invalid_argument("enable_tp: every rank needs a GDN key head and a kv head");
        std::vector<std::vector<ptp::Segment>> core_s(R), ctx_s(R), hid_s(R), mlp_s(R);
        for (unsigned q = 0; q < R; ++q) {
            core_s[q] = ptp::expand(ptp::mod_value_heads(KH, GH, keys[q]), vd);
            ctx_s[q] = {{kvs[q].begin * G * D, kvs[q].size() * G * D}};
            hid_s[q] = {{hs[q].begin * 64U, hs[q].size() * 64U}};
            mlp_s[q] = {{ms[q].begin * 64U, ms[q].size() * 64U}};
        }
        const auto vh = ptp::mod_value_heads(KH, GH, keys[rank]);
        std::vector<ptp::Segment> qkv_s{{keys[rank].begin * kd, keys[rank].size() * kd}, {KH * kd + keys[rank].begin * kd, keys[rank].size() * kd}};
        for (const auto& s : ptp::expand(vh, vd, 2U * KH * kd)) qkv_s.push_back(s);
        const auto z_s = ptp::expand(vh, vd);
        tp.rank = rank; tp.ranks = R; tp.gather = gather; tp.full_logits = full_logits && tp.head_split;
        tp.kb = keys[rank].begin; tp.nk = keys[rank].size(); tp.kv0 = kvs[rank].begin; tp.nkv = kvs[rank].size();
        tp.hq0 = tp.kv0 * G; tp.nq = tp.nkv * G;
        tp.gc = ptp::width(qkv_s); tp.gv = ptp::width(z_s); tp.gh = ptp::width(vh);
        tp.oc0 = hid_s[rank][0].global; tp.ocn = hid_s[rank][0].count;
        tp.gu0 = mlp_s[rank][0].global; tp.gun = mlp_s[rank][0].count;
        tp.hd0 = hc.cols[rank].global; tp.hdn = hc.cols[rank].count;
        unsigned maxw = 2U;
        for (const auto* s : {&core_s, &ctx_s, &hid_s, &mlp_s})
            for (const auto& v : *s) maxw = std::max(maxw, ptp::width(v));
        // Both default on (measured bitwise: ids == one node over 1200 tokens, same k histogram; faster on the four spec
        // contents and plain); =0 restores the FP32 gathers / the replicated drafter.
        static const bool f16_on = strix::envcfg::flag("STRIX_TP_F16_GATHER", true);
        static const bool split_draft_on = strix::envcfg::flag("STRIX_TP_SPLIT_DRAFT", true);
        tp.f16 = f16_on;
        tp.split_draft = split_draft_on && mtp.ok;
        if (tp.split_draft && mtp.blk.q.fmt != kIu4Fmt && !mtp.blk.q.row_bytes) throw std::runtime_error("enable_tp: MTP weights not splittable");
        if (tp.head_split)  // the rank's local logits (trunk head share) live in its slot; a replicated head uses `logits`
            for (const auto& c : hc.cols) maxw = std::max(maxw, c.count);
        if (tp.split_draft)  // the draft subset share (64-column blocks of at most V columns): +-1 unit each
            for (const auto& u : ptp::split_units(V / 64U, rates)) maxw = std::max(maxw, u.size() * 64U + 128U);
        tp.slot_floats = kMaxRows * maxw;
        alloc0(&tp.slots, std::size_t(R) * tp.slot_floats * 4U);
        alloc0(&tp.picks, std::size_t(R) * tp.pick_floats * 4U);
        if (tp.f16) alloc0(&tp.hslots, std::size_t(R) * tp.slot_floats * 2U);
        if (tp.split_draft) alloc0(&tp.didx, kMaxRows * 4U);
        tp.rates = rates;
        if (n_gdn) tp.core = tp_make_join(core_s, GV);
        tp.ctx = tp_make_join(ctx_s, QW);
        tp.hid = tp_make_join(hid_s, H);
        tp.mlp = tp_make_join(mlp_s, I);
        if (tp.full_logits) {  // split head only (full_logits requires it): one segment per rank
            std::vector<std::vector<ptp::Segment>> head_s;
            for (const auto& c : hc.cols) head_s.push_back({c});
            tp.head = tp_make_join(head_s, V);
        }
        tp_upload(&tp.sel_vh, ptp::select_map(vh));
        alloc0(&tp.bfull, std::size_t(kMaxRows) * GH * 4U);
        alloc0(&tp.afull, std::size_t(kMaxRows) * GH * 4U);
        const std::size_t ck = cfg.gdn_conv_kernel, kvb = std::size_t(committed) * KW * 2U;
        const std::size_t kvm = tp.split_draft ? std::size_t(opt.max_positions) * KW * 2U : 0U;  // whole MTP cache (its rows)
        std::uint8_t* tmp = nullptr;
        alloc0(&tmp, std::max({sb, cb, kvb, kvm, std::size_t(4)}));
        if (tp.split_draft)  // MTP K / V rows of this rank's kv heads (the split drafter's attention reads only its heads)
            for (std::uint16_t* c : {mtp.blk.k_cache, mtp.blk.v_cache}) {
                HK(hipMemcpyAsync(tmp, c, kvm, hipMemcpyDeviceToDevice, stream));
                HK(hipMemcpy2DAsync(c, std::size_t(tp.nkv) * D * 2U, tmp + std::size_t(tp.kv0) * D * 2U, std::size_t(KW) * 2U,
                                    std::size_t(tp.nkv) * D * 2U, opt.max_positions, hipMemcpyDeviceToDevice, stream));
            }
        for (unsigned l = 0; l < cfg.layers; ++l) {
            auto& y = L[l];
            if (gdn_index[l] != ~0U) {  // weights, then the committed matrix / conv history of this rank's heads and channels
                y.tqkv = tp_repack(y.qkv, qkv_s);
                y.tz = tp_repack(y.z, z_s);
                alloc0(&y.tconv, std::size_t(tp.gc) * ck * 4U);
                tp_rows(y.tconv, y.conv.data, qkv_s, ck * 4U);
                alloc0(&y.tdt, std::size_t(tp.gh) * 4U);
                tp_rows(y.tdt, y.dt.data, vh, 4U);
                alloc0(&y.ta, std::size_t(tp.gh) * 4U);
                tp_rows(y.ta, y.a.data, vh, 4U);
                HK(hipMemcpyAsync(tmp, y.gdn_state, sb, hipMemcpyDeviceToDevice, stream));
                tp_rows(y.gdn_state, tmp, vh, sb / GH);
                HK(hipMemcpyAsync(tmp, y.conv_state, cb, hipMemcpyDeviceToDevice, stream));
                tp_rows(y.conv_state, tmp, qkv_s, ck * 2U);
            } else if (committed) {  // K / V rows of this rank's kv heads, positions < committed
                for (std::uint16_t* c : {y.k_cache, y.v_cache}) {
                    HK(hipMemcpyAsync(tmp, c, kvb, hipMemcpyDeviceToDevice, stream));
                    HK(hipMemcpy2DAsync(c, std::size_t(tp.nkv) * D * 2U, tmp + std::size_t(tp.kv0) * D * 2U, std::size_t(KW) * 2U,
                                        std::size_t(tp.nkv) * D * 2U, committed, hipMemcpyDeviceToDevice, stream));
                }
            }
        }
        HK(hipStreamSynchronize(stream));
        HK(hipFree(tmp));
        vt_valid = 0;  // the V^T copy (wide windows) no longer matches the local caches
        kv8_valid = 0;  // nor the Int8G16 shadow
        tp.on = true;
        char buf[768];
        std::snprintf(buf, sizeof buf,
                      "tp rank %u/%u: gdn key heads [%u,+%u) value heads %u, kv heads [%u,+%u) q heads %u, hidden cols [%u,+%u), "
                      "mlp cols [%u,+%u), head %s [%u,+%u)%s; gathers/token %u (4/layer + %u), slot %u floats; core/ctx/gu gathers %s; "
                      "mtp drafter %s",
                      rank, R, tp.kb, tp.nk, tp.gh, tp.kv0, tp.nkv, tp.nq, tp.oc0, tp.ocn, tp.gu0, tp.gun,
                      tp.head_split ? "split" : "replicated", tp.hd0, tp.hdn, tp.full_logits ? " full logits" : "",
                      4U * cfg.layers + (tp.head_split ? 1U : 0U), tp.head_split ? 1U : 0U, tp.slot_floats, tp.f16 ? "fp16" : "fp32",
                      !mtp.ok ? "none" : tp.split_draft ? "split (6 gathers/call)" : "replicated");
        tp.receipt = buf;
    }

    HipRowsOut run_tp(const std::uint32_t* tokens, unsigned n, LogitRows want, bool defer) {
        if (n < 1U || n > kMaxRows) throw std::invalid_argument("tensor-parallel windows take 1..16 rows");
        if (pending) { rollback(0U); pending = 0; }  // an uncommitted window is discarded
        core::require_capacity(committed, n, opt.max_positions);
        core::validate_token_ids(tokens, n, cfg.vocab);
        const unsigned pos = committed;
        if (defer) HK(hipMemcpyAsync(bak_conv, conv_all, cb * n_gdn, hipMemcpyDeviceToDevice, stream));
        HK(hipMemcpyAsync(d_ids, tokens, n * 4U, hipMemcpyHostToDevice, stream));
        STRIX_HIP_LAUNCH(Rdna3Layout, core::embedding::embedding_rows_kernel<<<n, 256, 0, stream>>>(embd.data, embd.fmt, embd.row_bytes, H, d_ids, x));
        const unsigned nb = (n * H + 255U) / 256U;
        float* slot = tp_slot();
        // Decode launch fusion, as the one-rank pass (STRIX_DECODE_FUSE, default on; 0 = the separate launches): each
        // residual add folds into the next norm (src/ops/norm/norm_device.hpp: the same FP32 add, the same reduction) and
        // for rows <= 16 the norms store the prepared FP16 rows that the column shares of the IU4 projections read (one
        // prepare per input instead of one per projection). Same operands, same bits.
        const bool fuse = decode_fuse();
        const bool pre = fuse && n <= kMaxRows && iu4.xh && !core::dense_iu4::reference_flag();
        _Float16* const xh_pre = pre ? iu4.xh : nullptr;
        const float* carry = nullptr;  // the previous layer's joined MLP output, not yet added to x
        for (unsigned l = 0; l < cfg.layers; ++l) {
            auto& y = L[l];
            rmsnorm_fused(x, carry, y.attn_norm, H, cfg.rms_eps, xn, n, xh_pre, stream);
            carry = nullptr;
            if (gdn_index[l] != ~0U) {
                const std::size_t gi = gdn_index[l];
                tp_cols_x(y.tqkv, xn, pre, 0U, tp.gc, qkv, tp.gc, n);
                tp_cols_x(y.tz, xn, pre, 0U, tp.gv, z, tp.gv, n);
                linear(y.beta, xn, tp.bfull, n, stream, wide, iu4);
                linear(y.alpha, xn, tp.afull, n, stream, wide, iu4);
                STRIX_HIP_LAUNCH(Rdna3Layout, tp_select_kernel<<<1, 256, 0, stream>>>(tp.bfull, tp.sel_vh, GH, tp.gh, n, beta));
                STRIX_HIP_LAUNCH(Rdna3Layout, tp_select_kernel<<<1, 256, 0, stream>>>(tp.afull, tp.sel_vh, GH, tp.gh, n, gate));
                if (defer)
                    STRIX_HIP_LAUNCH(Rdna3Layout, core::row_copy::copy_three_planes_kernel<<<64, 256, 0, stream>>>(qkv, beta, gate, raw_qkv + gi * kMaxRows * GC, raw_beta + gi * kMaxRows * GH,
                                                               raw_gate + gi * kMaxRows * GH, n * tp.gc, n * tp.gh));
                HipGdnDimsStep g{};
                g.qkv = qkv; g.beta = beta; g.gate = gate; g.core = slot; g.matrix = y.gdn_state; g.z = z;
                g.conv_state = y.conv_state; g.norm = y.snorm.data;
                g.small_type = 0; g.head_dim = cfg.gdn_key_dim;
                g.kernel = cfg.gdn_conv_kernel; g.rows = n; g.qk_epsilon = 1e-6F; g.rms_epsilon = cfg.rms_eps;
                g.norm_kind = HipGdnGatedNorm::swish;
                tp_dims(y, g);
                if (defer) g.matrix_out = gdn_buf.target_at(gi * sb / 4U);
                hip_gdn_decode_step_dims(g, stream);
                const bool xh = tp_join_x(tp.core, n, core);
                tp_cols_x(y.out, core, xh, tp.oc0, tp.ocn, slot, tp.ocn, n);
            } else {
                tp_cols_x(y.q, xn, pre, 2U * D * tp.hq0, 2U * D * tp.nq, q_in, 2U * D * tp.nq, n);
                tp_cols_x(y.k, xn, pre, D * tp.kv0, D * tp.nkv, kk, D * tp.nkv, n);
                tp_cols_x(y.v, xn, pre, D * tp.kv0, D * tp.nkv, vv, D * tp.nkv, n);
                attn_core::dense_decode::Params p{n, tp.nq, tp.nkv, 2U * D, cfg.rotary_dim, pos, cfg.rms_eps,
                                                  1.0F / std::sqrt(float(D)), cfg.rope_theta, true};
                attn_core::dense_decode::launch<256>(p, q_in, kk, vv, reinterpret_cast<const float*>(y.qnorm.data),
                                                     reinterpret_cast<const float*>(y.knorm.data), qn, y.k_cache, y.v_cache, slot, stream);
                const bool xh = tp_join_x(tp.ctx, n, ctx);
                tp_cols_x(y.o, ctx, xh, tp.oc0, tp.ocn, slot, tp.ocn, n);
            }
            tp_join(tp.hid, n, proj);
            if (fuse) {
                rmsnorm_fused(x, proj, y.post_norm, H, cfg.rms_eps, xn, n, xh_pre, stream);
            } else {
                STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{x, proj, x}));
                rmsnorm(x, y.post_norm, H, cfg.rms_eps, xn, n, stream);
            }
            tp_gate_up(y.gate, y.up, xn, slot, n, pre);
            const bool xh = tp_join_x(tp.mlp, n, gu);
            tp_cols_x(y.down, gu, xh, tp.oc0, tp.ocn, slot, tp.ocn, n);
            tp_join(tp.hid, n, proj);
            if (fuse && l + 1U < cfg.layers) carry = proj;  // added by the next layer's input norm
            else STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{x, proj, x}));
        }
        HipRowsOut out;
        if (mtp.ok) {  // trunk hidden of every row for the MTP chain (replicated: x is the one-rank x)
            rmsnorm(x, onorm, H, cfg.rms_eps, mtp.hpost, n, stream);
            out.hidden_post = mtp.hpost;
            out.hidden_pre = x;
        }
        if (want != LogitRows::none) {
            const unsigned first = want == LogitRows::last ? n - 1U : 0U, m = want == LogitRows::last ? 1U : n;
            rmsnorm(x + std::size_t(first) * H, onorm, H, cfg.rms_eps, xn, m, stream);
            if (!tp.head_split) {  // the one-rank head on every rank
                linear(head, xn, logits, m, stream, wide, iu4);
                STRIX_HIP_LAUNCH(Rdna3Layout, argmax::mapped_status_kernel<<<m, 1024, 0, stream>>>(logits, V, d_arg, pick.dev));
                out.logits = logits;
            } else {
                tp_cols(head, xn, tp.hd0, tp.hdn, slot, tp.hdn, m);
                if (tp.full_logits) {  // gate fixtures: the whole rows, then the one-rank argmax
                    tp_join(tp.head, m, logits);
                    STRIX_HIP_LAUNCH(Rdna3Layout, argmax::mapped_status_kernel<<<m, 1024, 0, stream>>>(logits, V, d_arg, pick.dev));
                    out.logits = logits;
                } else {
                    float* mine = tp.picks + std::size_t(tp.rank) * tp.pick_floats;
                    STRIX_HIP_LAUNCH(Rdna3Layout, tp_pick_kernel<<<m, 1024, 0, stream>>>(slot, tp.hdn, tp.hdn, int(tp.hd0), mine));
                    tp_gather(tp.picks, tp.pick_floats, std::size_t(m) * 8U);
                    STRIX_HIP_LAUNCH(Rdna3Layout, tp_pick_join_kernel<<<1, 32, 0, stream>>>(tp.picks, tp.ranks, tp.pick_floats, m, d_arg));
                }
            }
            out.top = reinterpret_cast<const std::uint32_t*>(d_arg);
        }
        HK(hipGetLastError());
        if (defer) pending = n;
        else committed += n;
        return out;
    }

    HipRowsOut run(const std::uint32_t* tokens, unsigned n, LogitRows want, bool defer) {
        if (tp.on) return run_tp(tokens, n, want, defer);
        return run_range(0U, cfg.layers, tokens, n, want, defer);
    }

    // Layers [first, last) of one window (run == run_range(0, layers)). first > 0: the input rows are already in x
    // (import_hidden / a stream-ordered copy). Head only at the last layer; the window commits when `last` is the owned end.
    // Gate null control (STRIX_DENSE_NULL): one FP16 ulp up on one residual element (eager windows only: host round trip).
    void null_flip(float* at) {
        std::uint32_t bits = 0;
        HK(hipMemcpyAsync(&bits, at, 4, hipMemcpyDeviceToHost, stream));
        HK(hipStreamSynchronize(stream));
        bits = core::fp16_ulp_up_bits(bits);
        HK(hipMemcpyAsync(at, &bits, 4, hipMemcpyHostToDevice, stream));
        HK(hipStreamSynchronize(stream));
    }
    void configure_slots(unsigned count) {
        if (count == 0 || count > kMaxRows || !slots.empty() || tp.on
            || own_begin != 0 || own_end != cfg.layers || !opt.wide_exact
            || dense_null_site(cfg.layers, H))
            throw std::invalid_argument("packed slots require one exact full-model engine");
        if (opt.packed_paged_kv) slot_kv.set_capacity(std::size_t(count) * count_kv_blocks(opt.max_positions));
        book.configure(count, opt.max_positions, kMaxRows);
        slots.resize(count);
        if (mtp.ok) {  // each slot's MTP cache is allocated at its first reset_slot
            mtp_home_k = mtp.blk.k_cache;
            mtp_home_v = mtp.blk.v_cache;
            alloc0(&round_feed, HipEngine::kMtpRoundFeed * 4U);
            HK(hipHostMalloc(reinterpret_cast<void**>(&round_host), HipEngine::kMtpRoundFeed * 4U, hipHostMallocDefault));
            alloc0(&mtp_hin, std::size_t(kMaxRows) * H * 4U);
        }
    }

    static std::size_t count_kv_blocks(unsigned rows) {
        return (std::size_t(rows) + kKvBlockRows - 1U) / kKvBlockRows;
    }

    void trim_slot(Slot& slot, unsigned length) noexcept {
        const auto count = count_kv_blocks(length);
        while (slot.blocks.size() > count) {
            slot_kv.release(slot.blocks.back());
            slot.blocks.pop_back();
            slot.block_ptrs.pop_back();
        }
    }

    void extend_slot(Slot& slot, unsigned length) {
        const auto count = count_kv_blocks(length);
        const auto before = slot.blocks.size();
        while (slot.blocks.size() < count) {
            const auto block = slot_kv.acquire([&] {
                std::byte* memory = nullptr;
                HK(hipMalloc(&memory, kKvBlockRows * kv_pos_bytes));
                return SlotStorage(memory);
            });
            slot.blocks.push_back(block);
            slot.block_ptrs.push_back(reinterpret_cast<std::uint16_t*>(slot_kv[block].get()));
        }
        if (count > before)
            HK(hipMemcpyAsync(slot.kv_table + before, slot.block_ptrs.data() + before,
                             (count - before) * sizeof(std::uint16_t*), hipMemcpyHostToDevice, stream));
    }

    void release_slot(unsigned index) {
        auto& slot = slots.at(index);
        trim_slot(slot, 0);
        book.set_committed(index, 0);
    }

    // A staged group back to its committed state: conv history from the backup, KV pages past the length released.
    void restore_staged(const SlotGroup& work) {
        auto& slot = slots[work.slot];
        HK(hipMemcpyAsync(slot.conv, slot.conv_backup, cb * n_gdn, hipMemcpyDeviceToDevice, stream));
        trim_slot(slot, book.committed(work.slot));
    }

    void clear_staged() {
        for (const auto& work : book.pending()) restore_staged(work);
        book.discard();
    }

    void reset_slot(unsigned index) {
        auto& slot = slots.at(index);
        clear_staged();
        score_rows = 0;
        release_slot(index);
        // The packed slot keeps its lazy allocation with KV. Reuse the recurrent piece extents of the lone lane.
        const auto& layout = lone_state.layout();
        const std::size_t matrix_bytes = layout.slot_bytes(session::RecurrentPiece::matrix);
        const std::size_t conv_bytes = layout.slot_bytes(session::RecurrentPiece::conv);
        if (!slot.storage) {
            std::byte* storage = nullptr;
            const auto max_blocks = opt.packed_paged_kv ? count_kv_blocks(opt.max_positions) : 0U;
            slot.blocks.reserve(max_blocks);
            slot.block_ptrs.reserve(max_blocks);
            const auto kv_bytes = opt.packed_paged_kv ? max_blocks * sizeof(std::uint16_t*)
                : std::size_t(opt.max_positions) * kv_pos_bytes;
            const std::size_t state_bytes = 2U * (matrix_bytes + conv_bytes);
            HK(hipMalloc(&storage, state_bytes + kv_bytes));
            slot.storage.reset(storage);
            slot.matrix = reinterpret_cast<float*>(storage);
            slot.spare = reinterpret_cast<float*>(storage + matrix_bytes);
            slot.conv = reinterpret_cast<std::uint16_t*>(storage + 2U * matrix_bytes);
            slot.conv_backup = slot.conv + conv_bytes / sizeof(std::uint16_t);
            if (opt.packed_paged_kv) slot.kv_table = reinterpret_cast<std::uint16_t**>(storage + state_bytes);
            else slot.linear_kv = reinterpret_cast<std::uint16_t*>(storage + state_bytes);
        }
        if (mtp.ok && !slot.mtp_kv) {  // written from position 0 by the slot's MTP chain before any read
            std::byte* memory = nullptr;
            HK(hipMalloc(&memory, 2U * std::size_t(opt.max_positions) * KW * 2U));
            slot.mtp_kv.reset(memory);
        }
        HK(hipMemsetAsync(slot.matrix, 0, matrix_bytes, stream));
        HK(hipMemsetAsync(slot.conv, 0, conv_bytes, stream));
    }

    // Rows of a lone committed prompt window on one slot: wider than a packed forward on linear slot K/V (the session
    // window kernels: wide prefill attention), 16 on paged slot K/V.
    unsigned slot_prompt_rows() const { return opt.packed_paged_kv ? kMaxRows : std::max(kMaxRows, opt.prefill_rows); }

    // A lone committed prompt window on one slot through the session window: the slot's GDN state, conv history and
    // linear K/V take the session's place for the call (pointers only, the session's own kernels), then go back. Only
    // the last row is scored (its logits and pick).
    void prefill_slot(const SlotGroup& group, std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) {
        auto& slot = slots[group.slot];
        const std::size_t kv_stride = std::size_t(opt.max_positions) * KW;
        struct Saved {
            float* matrix;
            std::uint16_t *conv, *k, *v;
        };
        std::vector<Saved> saved(cfg.layers);
        const unsigned lone_committed = committed, lone_pending = pending;
        unsigned attn = 0;
        for (unsigned l = 0; l < cfg.layers; ++l) {
            auto& y = L[l];
            saved[l] = {y.gdn_state, y.conv_state, y.k_cache, y.v_cache};
            if (gdn_index[l] != ~0U) {
                y.gdn_state = slot.matrix + std::size_t(gdn_index[l]) * sb / sizeof(float);
                y.conv_state = slot.conv + std::size_t(gdn_index[l]) * cb / sizeof(std::uint16_t);
            } else {
                y.k_cache = slot.linear_kv + 2U * attn * kv_stride;
                y.v_cache = y.k_cache + kv_stride;
                ++attn;
            }
        }
        const auto restore = [&] {
            for (unsigned l = 0; l < cfg.layers; ++l) {
                auto& y = L[l];
                y.gdn_state = saved[l].matrix;
                y.conv_state = saved[l].conv;
                y.k_cache = saved[l].k;
                y.v_cache = saved[l].v;
            }
            committed = lone_committed;
            pending = lone_pending;
            vt_valid = 0;  // the V^T copy and the kv8 shadow hold slot rows now: rebuilt from the cache when read
            kv8_valid = 0;
        };
        committed = group.pos0;
        pending = 0;
        vt_valid = 0;
        kv8_valid = 0;
        try {
            slot_out = run_range(0, cfg.layers, tokens.data(), group.rows, LogitRows::last, false);
            HK(hipMemcpyAsync(top.data() + group.rows - 1U, slot_out.top, sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream));
            HK(hipStreamSynchronize(stream));
            pick.check("Qwen slot prompt head");
        } catch (...) {
            (void)hipStreamSynchronize(stream);
            restore();
            throw;
        }
        restore();
    }

    void forward_slots(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> tokens,
                       unsigned eager, std::span<std::uint32_t> top) {
        const bool wide = tokens.size() > kMaxRows && eager == groups.size();
        const bool lone = wide && groups.size() == 1U;
        const bool grouped = wide && groups.size() > 1U;
        const auto limit = lone ? slot_prompt_rows() : grouped ? slot_group_rows() : kMaxRows;
        if (groups.empty() || groups.size() > slots.size() || eager > groups.size()
            || tokens.empty() || tokens.size() > limit || top.size() != tokens.size())
            throw std::invalid_argument("invalid packed Qwen forward");
        for (const auto& group : groups)
            if (group.slot >= slots.size() || !slots[group.slot].storage)
                throw std::invalid_argument("invalid packed Qwen slot group");
        const auto packed = std::span<const SlotGroup>(book.plan(groups, limit));
        const unsigned rows = book.planned_rows();
        if (rows != tokens.size()) throw std::invalid_argument("packed Qwen groups do not cover the tokens");
        core::validate_token_ids(tokens.data(), rows, cfg.vocab);
        clear_staged();
        score_rows = 0;
        score_prompt_count = 0;
        if (lone) {
            prefill_slot(packed.front(), tokens, top);
        } else {
            // The grouped prompt pass stages every lane's state and publishes it only after scoring succeeds.
            const unsigned in_place = grouped ? 0U : eager;
            std::array<std::uint32_t, kMaxRows> group_top{};
            bool backed = false;
            try {
                stage_slots(packed, in_place);
                backed = true;
                slot_out = run_range(0, cfg.layers, tokens.data(), rows, LogitRows::all, false, packed, eager);
                HK(hipMemcpyAsync(grouped ? group_top.data() : top.data(), slot_out.top,
                                  (grouped ? packed.size() : rows) * sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream));
                HK(hipStreamSynchronize(stream));
                pick.check("Qwen packed head");
            } catch (...) {
                (void)hipStreamSynchronize(stream);
                if (backed) {
                    for (const auto& item : packed.subspan(in_place)) restore_staged(item);
                } else if (grouped) {
                    for (const auto& item : packed) trim_slot(slots[item.slot], item.pos0);
                }
                throw;
            }
            if (grouped) {
                for (std::size_t i = 0; i < packed.size(); ++i) {
                    const auto& item = packed[i];
                    auto& slot = slots[item.slot];
                    std::swap(slot.matrix, slot.spare);
                    const auto row = item.row0 + item.rows - 1U;
                    score_prompt_ends[i] = row;
                    top[row] = group_top[i];
                }
            }
        }
        book.finish_eager(eager);
        score_first = lone ? rows - 1U : 0U;
        score_rows = rows;
        if (grouped) score_prompt_count = static_cast<unsigned>(packed.size());
    }

    void stage_slots(std::span<const SlotGroup> packed, unsigned eager) {
        if (opt.packed_paged_kv) {
            for (const auto& item : packed) extend_slot(slots[item.slot], item.pos0 + item.rows);
        }
        for (const auto& item : packed.subspan(eager)) {
            auto& slot = slots[item.slot];
            HK(hipMemcpyAsync(slot.conv_backup, slot.conv, cb * n_gdn, hipMemcpyDeviceToDevice, stream));
        }
    }

    void commit_slots(std::span<const std::uint32_t> keep) {
        book.check_accept(keep);  // a staged window, one count per group, each <= its rows
        const auto& staged = book.pending();
        for (std::size_t i = 0; i < staged.size(); ++i) {
            const auto& item = staged[i];
            auto& slot = slots[item.slot];
            const unsigned kept = keep[i];
            if (kept == item.rows) {
                std::swap(slot.matrix, slot.spare);
            } else {
                HK(hipMemcpyAsync(slot.conv, slot.conv_backup, cb * n_gdn, hipMemcpyDeviceToDevice, stream));
                if (kept != 0) {
                    for (unsigned l = 0; l < cfg.layers; ++l) {
                        if (gdn_index[l] == ~0U) continue;
                        const std::size_t gi = gdn_index[l];
                        const std::size_t raw_row = gi * kMaxRows + item.row0;
                        auto g = gdn_step(L[l], kept);
                        g.qkv = raw_qkv + raw_row * GC;
                        g.beta = raw_beta + raw_row * GH;
                        g.gate = raw_gate + raw_row * GH;
                        g.core = core_r;
                        g.z += std::size_t(item.row0) * GV;
                        g.matrix = slot.matrix + gi * sb / sizeof(float);
                        g.conv_state = slot.conv + gi * cb / sizeof(std::uint16_t);
                        hip_gdn_decode_step_dims(g, stream);
                    }
                }
            }
            trim_slot(slot, item.pos0 + kept);
        }
        book.commit(keep);
        score_rows = 0;
    }

    // ---- MTP on packed slots (load_mtp before configure_slots): each slot owns its MTP K/V; the shared MtpChain of a lane
    // runs on the selected slot, and the round (spec::MtpRoundEngine) runs rows of several slots in ONE MTP pass.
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
    // Inputs are staged first (ids on the device, hidden rows into mtp_hin), so a row may write the hidden another row
    // reads; attention runs per slot stretch (same slot, consecutive positions) on that slot's cache. Every other launch
    // is mtp_layer's on n rows.
    void mtp_slot_rows(const HipEngine::MtpSlotRow* rows, unsigned n, bool post) {
        if (!mtp.ok || !mtp_hin) throw std::logic_error("mtp_slot_rows: load_mtp, then configure_slots");
        if (n < 1U || n > kMaxRows) throw std::invalid_argument("mtp_slot_rows: rows must be 1..16");
        std::array<std::uint32_t, kMaxRows> host_ids{};
        std::array<AttnRun, kMaxRows> runs{};
        unsigned run_count = 0;
        for (unsigned r = 0; r < n; ++r) {
            if (!rows[r].hidden) throw std::invalid_argument("mtp_slot_rows: hidden input required");
            core::require_capacity(rows[r].pos, 1U, opt.max_positions);
            if (!rows[r].dev_id) {
                if (rows[r].host_id >= cfg.vocab) throw std::invalid_argument("mtp_slot_rows: token id out of range");
                host_ids[r] = rows[r].host_id;
            }
        }
        for (unsigned r = 0; r < n;) {
            auto& slot = mtp_slot(rows[r].slot, "mtp_slot_rows");
            unsigned e = r + 1U;
            while (e < n && rows[e].slot == rows[r].slot && rows[e].pos == rows[e - 1U].pos + 1U) ++e;
            runs[run_count++] = {r, e - r, rows[r].pos, mtp_k_of(slot), mtp_v_of(slot)};
            r = e;
        }
        HK(hipMemcpyAsync(mtp.ids, host_ids.data(), n * 4U, hipMemcpyHostToDevice, stream));
        for (unsigned r = 0; r < n; ++r)
            if (rows[r].dev_id) HK(hipMemcpyAsync(mtp.ids + r, rows[r].dev_id, 4U, hipMemcpyDeviceToDevice, stream));
        for (unsigned r = 0; r < n;) {  // hidden rows, contiguous sources in one copy
            unsigned e = r + 1U;
            while (e < n && rows[e].hidden == rows[e - 1U].hidden + H) ++e;
            HK(hipMemcpyAsync(mtp_hin + std::size_t(r) * H, rows[r].hidden, std::size_t(e - r) * H * 4U,
                              hipMemcpyDeviceToDevice, stream));
            r = e;
        }
        bool want_top = false;
        for (unsigned r = 0; r < n; ++r) want_top = want_top || rows[r].top_out;
        const HipMtpOut o = mtp_layer(mtp.ids, mtp_hin, n, 0U, want_top, mtp.top, std::span<const AttnRun>(runs.data(), run_count));
        const float* hsrc = post ? o.hidden_post : o.hidden_pre;
        for (unsigned r = 0; r < n; ++r) {
            if (rows[r].top_out) HK(hipMemcpyAsync(rows[r].top_out, mtp.top + r, 4U, hipMemcpyDeviceToDevice, stream));
            if (rows[r].hidden_out)
                HK(hipMemcpyAsync(rows[r].hidden_out, hsrc + std::size_t(r) * H, std::size_t(H) * 4U, hipMemcpyDeviceToDevice, stream));
        }
        HK(hipGetLastError());
    }
    std::uint32_t* mtp_round_feed() {
        if (!round_feed) throw std::logic_error("mtp_round_feed: load_mtp, then configure_slots");
        return reinterpret_cast<std::uint32_t*>(round_feed);
    }
    void mtp_round_read(unsigned n, std::uint32_t* host) {
        if (!round_feed || n > HipEngine::kMtpRoundFeed) throw std::invalid_argument("mtp_round_read: no round feed or bad count");
        HK(hipMemcpyAsync(round_host, round_feed, std::size_t(n) * 4U, hipMemcpyDeviceToHost, stream));
        HK(hipStreamSynchronize(stream));
        pick.check("mtp_round_read");
        std::memcpy(host, round_host, std::size_t(n) * 4U);
    }

    HipGdnDimsStep gdn_step(const Layer& y, unsigned rows) const {
        HipGdnDimsStep g{};
        g.qkv = qkv; g.beta = beta; g.gate = gate; g.core = core; g.matrix = y.gdn_state; g.z = z;
        g.conv_state = y.conv_state; g.conv = y.conv.data; g.dt = y.dt.data; g.a = y.a.data; g.norm = y.snorm.data;
        g.small_type = 0; g.key_heads = cfg.gdn_key_heads; g.value_heads = GH; g.head_dim = cfg.gdn_key_dim;
        g.kernel = cfg.gdn_conv_kernel; g.rows = rows; g.qk_epsilon = 1e-6F; g.rms_epsilon = cfg.rms_eps;
        g.norm_kind = HipGdnGatedNorm::swish;
        return g;
    }

    void gdn_slots(const Layer& y, std::size_t gi, std::span<const SlotGroup> packed, unsigned eager) {
        static const bool grouped = strix::envcfg::flag("STRIX_QWEN_PACKED_GDN_GROUPED", false);
        if (grouped && packed.size() > 1U) {
            static_assert(kMaxRows <= kHipGdnSlotGroups);
            HipGdnSlotGroups groups{};
            groups.count = static_cast<unsigned>(packed.size());
            unsigned rows = 0;
            for (unsigned i = 0; i < groups.count; ++i) {
                const auto& item = packed[i];
                const auto& slot = slots[item.slot];
                groups.group[i] = {
                    item.row0, item.rows,
                    slot.conv + gi * cb / sizeof(std::uint16_t),
                    slot.matrix + gi * sb / sizeof(float),
                    i >= eager ? slot.spare + gi * sb / sizeof(float) : nullptr,
                };
                rows += item.rows;
            }
            hip_gdn_decode_step_slots(gdn_step(y, rows), groups, stream);
            return;
        }
        for (std::size_t i = 0; i < packed.size(); ++i) {
            const auto& item = packed[i];
            const auto& slot = slots[item.slot];
            const std::size_t row = item.row0;
            auto g = gdn_step(y, item.rows);
            g.qkv += row * GC;
            g.beta += row * GH;
            g.gate += row * GH;
            g.z += row * GV;
            g.core += row * GV;
            g.matrix = slot.matrix + gi * sb / sizeof(float);
            g.conv_state = slot.conv + gi * cb / sizeof(std::uint16_t);
            if (i >= eager) g.matrix_out = slot.spare + gi * sb / sizeof(float);
            hip_gdn_decode_step_dims(g, stream);
        }
    }

    void attention_slots(const Layer& y, unsigned layer, std::span<const SlotGroup> packed) {
        const auto kv_rows = opt.packed_paged_kv ? kKvBlockRows : opt.max_positions;
        const std::size_t kv_stride = std::size_t(kv_rows) * KW;
        for (const auto& item : packed) {
            const auto& slot = slots[item.slot];
            const std::size_t plane = 2U * layer * kv_stride;
            const std::size_t row = item.row0;
            const attn_core::dense_decode::Params p{item.rows, cfg.heads, cfg.kv_heads, 2U * D, cfg.rotary_dim,
                                                   item.pos0, cfg.rms_eps, 1.0F / std::sqrt(float(D)),
                                                   cfg.rope_theta, true};
            const auto launch = [&](auto k_cache, auto v_cache) {
                attn_core::dense_decode::launch<256>(p, q_in + row * 2U * QW, kk + row * KW, vv + row * KW,
                    reinterpret_cast<const float*>(y.qnorm.data), reinterpret_cast<const float*>(y.knorm.data),
                    qn + row * QW, k_cache, v_cache, ctx + row * QW, stream);
            };
            if (opt.packed_paged_kv) {
                using Cache = attn_core::dense_decode::PagedCache<std::uint16_t, kKvBlockRows>;
                launch(Cache{slot.kv_table, plane}, Cache{slot.kv_table, plane + kv_stride});
            } else {
                launch(slot.linear_kv + plane, slot.linear_kv + plane + kv_stride);
            }
        }
    }

    // ---- looped depth -------------------------------------------------------------------------------------------------
    template <class T> T* loop_alloc(std::size_t bytes, bool state) {
        T* p = nullptr;
        alloc0(&p, bytes);
        HK(hipMemsetAsync(p, 0, bytes, stream));
        if (state) { lp.state.emplace_back(p, bytes); lp.state_bytes += bytes; }
        else lp.owned.push_back(p);
        return p;
    }
    float* loop_f32(const std::vector<float>& v) {
        auto* p = loop_alloc<float>(v.size() * 4U, false);
        HK(hipMemcpy(p, v.data(), v.size() * 4U, hipMemcpyHostToDevice));
        lp.adapter_bytes += v.size() * 4U;
        return p;
    }
    Tensor loop_gain(const std::vector<float>& v) {  // FP32 gain of the shared rmsnorm (plain stored weight)
        Tensor t;
        t.data = reinterpret_cast<std::uint8_t*>(loop_f32(v));
        t.inputs = unsigned(v.size()); t.outputs = 1U; t.fmt = 0U; t.bytes = t.row_bytes = v.size() * 4U;
        return t;
    }
    Tensor loop_rows(const core::AdapterMatrix& m) {  // BF16 rows of the shared dense family (inputs % 16)
        if (m.cols % 16U != 0U) throw std::invalid_argument("loop adapter: projection inputs must be a multiple of 16");
        std::vector<std::uint16_t> h(m.w.size());
        for (std::size_t i = 0; i < h.size(); ++i) h[i] = numeric::bf16_bits::float_to_bf16(m.w[i]);
        Tensor t;
        t.data = loop_alloc<std::uint8_t>(h.size() * 2U, false);
        HK(hipMemcpy(t.data, h.data(), h.size() * 2U, hipMemcpyHostToDevice));
        t.inputs = m.cols; t.outputs = m.rows; t.fmt = 30U; t.row_bytes = std::size_t(m.cols) * 2U; t.bytes = h.size() * 2U;
        lp.adapter_bytes += t.bytes;
        return t;
    }

    std::string load_loop_adapter(const core::LoopPlan& plan, const core::LoopAdapterPack& pack, const core::ThinkingRows& think) {
        if (lp.on) throw std::logic_error("load_loop_adapter: already loaded");
        if (tp.on || mtp.ok) throw std::logic_error("load_loop_adapter: before load_mtp / enable_tp (the looped depth runs one rank, no MTP)");
        if (own_begin != 0U || own_end != cfg.layers) throw std::logic_error("load_loop_adapter: needs the whole model on this rank");
        if (opt.decode_kv != DecodeKv::exact)
            throw std::invalid_argument("looped depth: decode KV must be exact (the split / kv8 shadows are per physical layer)");
        if (!plan.valid() || !plan.looped() || plan.layers != cfg.layers || plan.first == 0U)
            throw std::invalid_argument("looped depth: the plan must loop a range after layer 0 of this trunk");
        if (plan.kv != core::LoopKv::per_pass || plan.state != core::LoopState::per_pass || plan.exit != core::LoopExit::fixed)
            throw std::invalid_argument("looped depth: this engine executes per-pass KV / state and a fixed exit");
        if (pack.hidden != H || pack.passes != plan.passes || pack.entry.size() + 1U != plan.passes)
            throw std::invalid_argument("looped depth: the adapter pack was folded for another depth or width");
        const unsigned T = plan.passes, RS = std::max(kMaxRows, opt.prefill_rows);
        lp.plan = plan;
        lp.omega = pack.omega;
        lp.think = think;
        lp.norm_a = loop_gain(pack.norm_a);
        lp.norm_s = loop_gain(pack.norm_s);
        lp.entry_as = loop_rows(pack.entry_a_state);
        lp.entry_aa = loop_rows(pack.entry_a_anchor);
        lp.entry_b = loop_rows(pack.entry_b);
        for (const auto& e : pack.entry) {
            lp.gate_state.push_back(loop_f32(e.gate_state));
            lp.gate_mix.push_back(loop_f32(e.gate_mix));
        }
        // Projection widths (input, output) of each site in this trunk, checked against the pack.
        const auto widths = [&](core::AdapterSite s) -> std::pair<unsigned, unsigned> {
            using S = core::AdapterSite;
            switch (s) {
            case S::gdn_qkv: return {H, GC};
            case S::gdn_a: case S::gdn_b: return {H, GH};
            case S::gdn_out: return {GV, H};
            case S::attn_q: return {H, 2U * QW};
            case S::attn_k: case S::attn_v: return {H, KW};
            case S::attn_o: return {QW, H};
            case S::mlp_up: return {H, I};
            case S::mlp_down: return {I, H};
            default: return {0U, 0U};
            }
        };
        unsigned rank_max = std::max(pack.entry_b.cols, 1U);
        lp.layers.assign(cfg.layers, LoopLayer{});
        for (const auto& lpk : pack.layers) {
            if (lpk.layer >= cfg.layers) throw std::invalid_argument("loop adapter: layer past the trunk");
            const bool core_layer = plan.is_core(lpk.layer);
            if (core_layer != lpk.core)
                throw std::invalid_argument("loop adapter: layer " + std::to_string(lpk.layer) + " role differs from the plan");
            auto& dst = lp.layers[lpk.layer];
            const bool gdn = gdn_index[lpk.layer] != ~0U;
            for (const auto& lo : lpk.lora) {
                using S = core::AdapterSite;
                const bool gdn_site = lo.site == S::gdn_qkv || lo.site == S::gdn_a || lo.site == S::gdn_b || lo.site == S::gdn_out;
                const bool attn_site = lo.site == S::attn_q || lo.site == S::attn_k || lo.site == S::attn_v || lo.site == S::attn_o;
                const auto [in, out] = widths(lo.site);
                if ((gdn_site && !gdn) || (attn_site && gdn) || lo.a.cols != in || lo.b.empty() || lo.b.front().rows != out ||
                    lo.b.size() != (core_layer ? T - 1U : 1U))
                    throw std::invalid_argument("loop adapter: layer " + std::to_string(lpk.layer) + " site " +
                                                std::string(core::adapter_site_name(lo.site)) + " does not fit this trunk");
                LoopLora l;
                l.site = lo.site;
                l.a = loop_rows(lo.a);
                for (const auto& b : lo.b) l.b.push_back(loop_rows(b));
                rank_max = std::max(rank_max, lo.a.rows);
                dst.lora.push_back(std::move(l));
            }
            if (core_layer) {
                if (lpk.mixer.size() + 1U != T || lpk.mixer_norm.size() != H)
                    throw std::invalid_argument("loop adapter: core layer " + std::to_string(lpk.layer) + " lacks its mixer");
                dst.norm = loop_gain(lpk.mixer_norm);
                dst.mix_a = loop_rows(lpk.mix_a);
                dst.mix_b = loop_rows(lpk.mix_b);
                rank_max = std::max(rank_max, lpk.mix_a.rows);
                for (const auto& m : lpk.mixer) {
                    dst.gamma.push_back(loop_f32(m.gamma));
                    dst.kappa.push_back(loop_f32(m.kappa));
                }
            }
        }
        for (unsigned l = plan.first; l < plan.end; ++l)
            if (!lp.layers[l].mix_a.data) throw std::invalid_argument("loop adapter: core layer " + std::to_string(l) + " has no mixer");
        // Per-pass layers: the trunk's weights, their own KV (max_positions rows) and GDN matrix / conv state.
        lp.pass_layers.assign(T - 1U, {});
        for (unsigned p = 1; p < T; ++p)
            for (unsigned l = plan.first; l < plan.end; ++l) {
                Layer y = L[l];
                y.v_t = nullptr;
                y.k8 = y.v8 = nullptr;
                y.k8_scale = y.v8_scale = nullptr;
                if (gdn_index[l] != ~0U) {
                    y.gdn_state = loop_alloc<float>(sb, true);
                    y.conv_state = loop_alloc<std::uint16_t>(cb, true);
                } else {
                    const std::size_t kb = std::size_t(opt.max_positions) * KW * 2U;
                    y.k_cache = loop_alloc<std::uint16_t>(kb, true);
                    y.v_cache = loop_alloc<std::uint16_t>(kb, true);
                }
                lp.pass_layers[p - 1U].push_back(y);
            }
        const auto rows = [&](std::size_t width) { return loop_alloc<float>(width * RS * 4U, false); };
        lp.anchor = rows(H);
        lp.m_prev = rows(H);
        lp.ns = rows(H);
        lp.na = rows(H);
        lp.delta = rows(H);
        lp.ta = rows(rank_max);
        lp.t = rows(rank_max);
        lp.site = rows(std::max<std::size_t>({H, GC, 2U * QW, I}));
        lp.g = rows(I);
        lp.u = rows(I);
        lp.think_dev = loop_alloc<std::uint8_t>(RS, false);
        HK(hipHostMalloc(reinterpret_cast<void**>(&lp.think_host), RS, hipHostMallocDefault));
        HK(hipStreamSynchronize(stream));
        lp.on = true;
        char line[320];
        std::snprintf(line, sizeof line,
                      "loop: %u passes over layers %u..%u (pass 0 stock, per-pass KV/GDN state %.1f MiB), adapter %.1f MiB "
                      "(BF16 rows), extrapolation omega %.2f on %s",
                      T, plan.first, plan.end - 1U, double(lp.state_bytes) / double(1U << 20),
                      double(lp.adapter_bytes) / double(1U << 20), double(lp.omega),
                      lp.omega == 0.0F ? "no rows" : think.enabled() ? "thinking rows" : "no rows (no think token ids)");
        return line;
    }

    // y += B (A x) of one adapter site (no-op when the layer has none); slot = pass - 1 (core) or 0 (coda).
    void loop_lora(const LoopLayer* ad, core::AdapterSite s, unsigned slot, const float* in, float* out, unsigned n) {
        const LoopLora* q = ad ? ad->find(s) : nullptr;
        if (!q) return;
        const Tensor& b = q->b[std::min<std::size_t>(slot, q->b.size() - 1U)];
        linear(q->a, in, lp.t, n, stream, wide, iu4);
        linear(b, lp.t, lp.site, n, stream, wide, iu4);
        loop_add(out, lp.site, std::size_t(n) * b.outputs);
    }
    void loop_add(float* acc, const float* rhs, std::size_t count) {
        const auto blocks = unsigned(std::min<std::size_t>((count + 255U) / 256U, 4096U));
        STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<true><<<blocks, 256, 0, stream>>>(count, core::pointwise::Add{acc, rhs, acc}));
    }

    // One layer of a looped window on x (the full residual stream) with the adapter sites of `ad` (null: stock layer),
    // in the separate-launch form of the stock layer (no decode fusion, exact decode attention).
    void loop_layer(Layer& y, unsigned l, unsigned n, unsigned pos, const LoopLayer* ad, unsigned slot) {
        using S = core::AdapterSite;
        const unsigned nb = (n * H + 255U) / 256U;
        rmsnorm(x, y.attn_norm, H, cfg.rms_eps, xn, n, stream);
        if (gdn_index[l] != ~0U) {
            linear(y.qkv, xn, qkv, n, stream, wide, iu4);
            loop_lora(ad, S::gdn_qkv, slot, xn, qkv, n);
            linear(y.z, xn, z, n, stream, wide, iu4);
            linear(y.beta, xn, beta, n, stream, wide, iu4);
            loop_lora(ad, S::gdn_b, slot, xn, beta, n);
            linear(y.alpha, xn, gate, n, stream, wide, iu4);
            loop_lora(ad, S::gdn_a, slot, xn, gate, n);
            hip_gdn_decode_step_dims(gdn_step(y, n), stream);
            linear(y.out, core, proj, n, stream, wide, iu4);
            loop_lora(ad, S::gdn_out, slot, core, proj, n);
        } else {
            linear(y.q, xn, q_in, n, stream, wide, iu4);
            loop_lora(ad, S::attn_q, slot, xn, q_in, n);
            linear(y.k, xn, kk, n, stream, wide, iu4);
            loop_lora(ad, S::attn_k, slot, xn, kk, n);
            linear(y.v, xn, vv, n, stream, wide, iu4);
            loop_lora(ad, S::attn_v, slot, xn, vv, n);
            attn_core::dense_decode::Params p{n, cfg.heads, cfg.kv_heads, 2U * D, cfg.rotary_dim, pos, cfg.rms_eps,
                                              1.0F / std::sqrt(float(D)), cfg.rope_theta, true};
            attn_core::dense_decode::launch<256>(p, q_in, kk, vv, reinterpret_cast<const float*>(y.qnorm.data),
                                                 reinterpret_cast<const float*>(y.knorm.data), qn, y.k_cache, y.v_cache, ctx, stream);
            linear(y.o, ctx, proj, n, stream, wide, iu4);
            loop_lora(ad, S::attn_o, slot, ctx, proj, n);
        }
        STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{x, proj, x}));
        rmsnorm(x, y.post_norm, H, cfg.rms_eps, xn, n, stream);
        if (ad && ad->mlp_lora()) {  // up / down sites need the separate gate and up rows
            linear(y.gate, xn, lp.g, n, stream, wide, iu4);
            linear(y.up, xn, lp.u, n, stream, wide, iu4);
            loop_lora(ad, S::mlp_up, slot, xn, lp.u, n);
            STRIX_HIP_LAUNCH(Rdna3Layout, ops::glu::swiglu_grid_kernel<<<1024, 256, 0, stream>>>(lp.g, lp.u, gu, std::size_t(n) * I,
                                                                                                  ops::glu::NoPreparedStore{}));
            linear(y.down, gu, proj, n, stream, wide, iu4);
            loop_lora(ad, S::mlp_down, slot, gu, proj, n);
        } else {
            mlp(y.gate, y.up, y.down, xn, gu, proj, n, stream, wide, iu4);
        }
        STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{x, proj, x}));
    }

    // A committed window over the visits of the LoopPlan (strix/core/loop_plan.hpp LoopPlan::visit). Pass p >= 1 of the
    // core range: entry from the stream m of the previous pass and the anchor a (stream after layer first-1), then
    // before each core layer the mixer over rmsnorm(m), then the layer on its own state with the LoRA scale of the pass.
    // After the last pass the extrapolation from m of the previous pass (thinking rows), then the coda and the head.
    HipRowsOut run_looped(unsigned first, unsigned last, const std::uint32_t* tokens, unsigned n, LogitRows want, bool defer,
                          bool packed) {
        if (defer || packed || first != 0U || last != cfg.layers)
            throw std::invalid_argument("looped depth: committed windows over the whole model only (no forward_rows, slots or layer ranges)");
        if (n < 1U || n > std::max(kMaxRows, opt.prefill_rows)) throw std::invalid_argument("rows must be 1..prefill_rows");
        if (pending) { rollback(0U); pending = 0; }
        core::require_capacity(committed, n, opt.max_positions);
        core::validate_token_ids(tokens, n, cfg.vocab);
        const unsigned pos = committed;
        // No flash V^T copy and no kv8 shadow is written by a looped window: their valid prefixes stop here.
        win_vt_from = std::min(vt_valid, pos);
        vt_valid = win_vt_from;
        win_kv8_from = std::min(kv8_valid, pos);
        kv8_valid = win_kv8_from;
        HK(hipStreamSynchronize(stream));  // the pinned think rows of the previous window were consumed
        const bool inside_after = lp.think.mark(tokens, n, lp.think_host);
        HK(hipMemcpyAsync(lp.think_dev, lp.think_host, n, hipMemcpyHostToDevice, stream));
        HK(hipMemcpyAsync(d_ids, tokens, n * 4U, hipMemcpyHostToDevice, stream));
        STRIX_HIP_LAUNCH(Rdna3Layout, core::embedding::embedding_rows_kernel<<<n, 256, 0, stream>>>(embd.data, embd.fmt, embd.row_bytes, H, d_ids, x));
        namespace lad = core::loop_adapter_device;
        const auto& P = lp.plan;
        const std::size_t row_bytes = std::size_t(n) * H * 4U;
        for (unsigned v = 0; v < P.visits(); ++v) {
            const auto visit = P.visit(v);
            const unsigned l = visit.physical_layer, pass = visit.pass;
            const LoopLayer* ad = &lp.layers[l];
            if (P.is_core(l) && pass >= 1U) {
                if (l == P.first) {  // entry; m of the previous pass stays in m_prev for the mixers and the extrapolation
                    HK(hipMemcpyAsync(lp.m_prev, x, row_bytes, hipMemcpyDeviceToDevice, stream));
                    rmsnorm(lp.m_prev, lp.norm_s, H, core::kAdapterNormEps, lp.ns, n, stream);
                    linear(lp.entry_as, lp.ns, lp.t, n, stream, wide, iu4);
                    loop_add(lp.t, lp.ta, std::size_t(n) * lp.entry_as.outputs);
                    linear(lp.entry_b, lp.t, lp.delta, n, stream, wide, iu4);
                    STRIX_HIP_LAUNCH(Rdna3Layout, lad::entry_combine_rows<<<n, lad::kThreads, 0, stream>>>(
                                                      lad::EntryArgs{lp.anchor, lp.ns, lp.delta, lp.gate_state[pass - 1U],
                                                                     lp.gate_mix[pass - 1U], x, H}));
                }
                rmsnorm(lp.m_prev, ad->norm, H, core::kAdapterNormEps, lp.ns, n, stream);  // mixer: u = rmsnorm(m)
                linear(ad->mix_a, lp.ns, lp.t, n, stream, wide, iu4);
                linear(ad->mix_b, lp.t, lp.delta, n, stream, wide, iu4);
                const std::size_t count = std::size_t(n) * H;
                const auto blocks = unsigned(std::min<std::size_t>((count + 255U) / 256U, 4096U));
                STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<true><<<blocks, 256, 0, stream>>>(
                                                  count, lad::MixerCombine{x, lp.delta, ad->gamma[pass - 1U], ad->kappa[pass - 1U], H}));
                loop_layer(lp.pass_layers[pass - 1U][l - P.first], l, n, pos, ad, pass - 1U);
            } else {
                loop_layer(L[l], l, n, pos, P.is_core(l) ? nullptr : ad, 0U);  // pass 0 of the core range is stock
            }
            if (l + 1U == P.first && pass == 0U) {  // anchor a and the anchor half of the entry projection (once per window)
                HK(hipMemcpyAsync(lp.anchor, x, row_bytes, hipMemcpyDeviceToDevice, stream));
                rmsnorm(lp.anchor, lp.norm_a, H, core::kAdapterNormEps, lp.na, n, stream);
                linear(lp.entry_aa, lp.na, lp.ta, n, stream, wide, iu4);
            }
            if (l + 1U == P.end && pass + 1U == P.passes)  // extrapolation from m of the previous pass (m_prev)
                STRIX_HIP_LAUNCH(Rdna3Layout, lad::loopcd_rows<<<n, lad::kThreads, 0, stream>>>(
                                                  lad::LoopCdArgs{x, lp.m_prev, lp.think_dev, lp.omega, H}));
        }
        HipRowsOut out;
        if (want != LogitRows::none) {  // the head of run_range (same final norm, 16-row slices, argmax of the last row)
            const unsigned f = want == LogitRows::last ? n - 1U : 0U, m = want == LogitRows::last ? 1U : n;
            float* lg = logits;
            if (m > kMaxRows) {
                if (!wide_logits) alloc0(&wide_logits, std::size_t(V) * std::max(kMaxRows, opt.prefill_rows) * 4U);
                lg = wide_logits;
            }
            rmsnorm(x + std::size_t(f) * H, onorm, H, cfg.rms_eps, xn, m, stream);
            for (unsigned r = 0; r < m; r += kMaxRows)
                linear(head, xn + std::size_t(r) * H, lg + std::size_t(r) * V, std::min(kMaxRows, m - r), stream, wide, iu4);
            if (m > kMaxRows)
                STRIX_HIP_LAUNCH(Rdna3Layout, argmax::mapped_status_kernel<<<1, 1024, 0, stream>>>(lg + std::size_t(m - 1U) * V, V, d_arg, pick.dev));
            else
                STRIX_HIP_LAUNCH(Rdna3Layout, argmax::mapped_status_kernel<<<m, 1024, 0, stream>>>(lg, V, d_arg, pick.dev));
            out.logits = lg;
            out.top = reinterpret_cast<const std::uint32_t*>(d_arg);
        }
        HK(hipGetLastError());
        lp.think.inside = inside_after;
        committed += n;
        return out;
    }

    HipRowsOut run_range(unsigned first, unsigned last, const std::uint32_t* tokens, unsigned n, LogitRows want, bool defer,
                         std::span<const SlotGroup> packed = {}, unsigned eager = 0) {
        if (tp.on) throw std::logic_error("tensor-parallel windows run the whole model (forward_rows / forward_commit)");
        if (lp.on) return run_looped(first, last, tokens, n, want, defer, !packed.empty());
        if (first >= last || first < own_begin || last > own_end)
            throw std::invalid_argument("layer range must be non-empty and inside the owned range");
        if (defer && (own_begin != 0U || own_end != cfg.layers || first != 0U || last != cfg.layers))
            throw std::invalid_argument("deferred windows (forward_rows / commit) need the whole model on this rank");
        if (want != LogitRows::none && last != cfg.layers) throw std::invalid_argument("logits need the range to end at the last layer");
        const bool grouped = !packed.empty() && n > kMaxRows;
        const unsigned limit = defer ? kMaxRows : packed.empty() ? std::max(kMaxRows, opt.prefill_rows)
            : grouped && eager == packed.size() ? slot_group_rows() : kMaxRows;
        if (n == 0U || n > limit)
            throw std::invalid_argument("rows exceed the Qwen forward window");
        if (packed.empty()) {
            if (pending) { rollback(0U); pending = 0; }  // an uncommitted window is discarded
            core::require_capacity(committed, n, opt.max_positions);
            if (first == 0U) core::validate_token_ids(tokens, n, cfg.vocab);
        }
        const unsigned pos = committed;
        // GDN matrices: a deferred window reads the committed buffer and writes the spare (gdn_buf), no snapshot copy.
        if (defer) HK(hipMemcpyAsync(bak_conv, conv_all, cb * n_gdn, hipMemcpyDeviceToDevice, stream));
        if (first == 0U) {
            HK(hipMemcpyAsync(d_ids, tokens, n * 4U, hipMemcpyHostToDevice, stream));
            STRIX_HIP_LAUNCH(Rdna3Layout, core::embedding::embedding_rows_kernel<<<n, 256, 0, stream>>>(embd.data, embd.fmt, embd.row_bytes, H, d_ids, x));
        }
        const unsigned nb = (n * H + 255U) / 256U;
        const bool flash = packed.empty() && wide_flash(n);
        if (packed.empty() && first == stage_begin) {  // once per window: a later range of the same window (one-process cut) reuses it
            win_vt_from = std::min(vt_valid, pos);
            vt_valid = flash ? pos + n : win_vt_from;
            win_kv8_from = std::min(kv8_valid, pos);
            kv8_valid = decode_kv_shadow(opt.decode_kv) && !tp.on ? pos + n : win_kv8_from;
        }
        const unsigned vt_from = win_vt_from;
        // Decode launch fusion (STRIX_DECODE_FUSE, default on; 0 = the separate launches): each residual add folds into the
        // next norm, and for rows <= 16 the norms / the SiLU pass store the prepared FP16 rows of the next IU4 projections
        // (one prepare per input instead of one per projection). Same arithmetic, same bits.
        const bool fuse = decode_fuse();
        const bool pre = fuse && n <= kMaxRows && iu4.xh && !core::dense_iu4::reference_flag();
        _Float16* const xh_pre = pre ? iu4.xh : nullptr;
        const float* carry = nullptr;  // the previous MLP output, not yet added to x
        const core::NullSite* null_site = packed.empty() ? dense_null_site(cfg.layers, H) : nullptr;
        unsigned attn_layer = 0;
        for (unsigned l = first; l < last; ++l) {
            auto& y = L[l];
            if (null_site != nullptr && null_site->layer == l && null_site->pos >= pos && null_site->pos < std::uint64_t(pos) + n)
                null_flip(x + std::size_t(null_site->pos - pos) * H + null_site->elem);
            rmsnorm_fused(x, carry, y.attn_norm, H, cfg.rms_eps, xn, n, xh_pre, stream);
            carry = nullptr;
            if (gdn_index[l] != ~0U) {
                group_ready({{&y.qkv, qkv}, {&y.z, z}}, xn, pre, n, stream, wide, iu4);
                linear(y.beta, xn, beta, n, stream, wide, iu4);
                linear(y.alpha, xn, gate, n, stream, wide, iu4);
                const std::size_t gi = gdn_index[l];
                if (defer || eager < packed.size()) {
                    STRIX_HIP_LAUNCH(Rdna3Layout, core::row_copy::copy_three_planes_kernel<<<64, 256, 0, stream>>>(qkv, beta, gate, raw_qkv + gi * kMaxRows * GC, raw_beta + gi * kMaxRows * GH,
                                                               raw_gate + gi * kMaxRows * GH, n * GC, n * GH));
                }
                if (packed.empty()) {
                    auto g = gdn_step(y, n);
                    if (defer) g.matrix_out = gdn_buf.target_at(gi * sb / sizeof(float));
                    hip_gdn_decode_step_dims(g, stream);
                } else {
                    gdn_slots(y, gi, packed, grouped ? 0U : eager);
                }
                linear(y.out, core, proj, n, stream, wide, iu4);
            } else {
                group_ready({{&y.q, q_in}, {&y.k, kk}, {&y.v, vv}}, xn, pre, n, stream, wide, iu4);
                attn_core::dense_decode::Params p{n, cfg.heads, cfg.kv_heads, 2U * D, cfg.rotary_dim, pos, cfg.rms_eps,
                                                  1.0F / std::sqrt(float(D)), cfg.rope_theta, true};
                const auto* qg = reinterpret_cast<const float*>(y.qnorm.data);
                const auto* kg = reinterpret_cast<const float*>(y.knorm.data);
                // Packed slots attend over their paged KV; the single-session cache, its shadow and the split walk are not touched.
                const bool slots = !packed.empty();
                const bool split = !slots && !flash && split_on();
                if (slots)
                    attention_slots(y, attn_layer++, packed);
                else if (flash)
                    attn_core::dense_decode_flash::launch<256, 6>(p, q_in, kk, vv, qg, kg, qn, y.k_cache, y.v_cache,
                                                                  y.v_t, vt_stride, vt_from, ffail, fws, fws_floats, ctx, stream);
                else if (split)
                    attn_core::dense_decode::prep<256>(p, q_in, kk, vv, qg, kg, qn, y.k_cache, y.v_cache, stream);
                else
                    attn_core::dense_decode::launch<256>(p, q_in, kk, vv, qg, kg, qn, y.k_cache, y.v_cache, ctx, stream);
                // The shadow follows every cache write of the window, prefill and decode alike (one writer).
                if (y.k8 != nullptr && !tp.on && !slots) {
                    namespace acs = attn_core::cache_shadow;
                    using strix::attn::cache_shadow::Form;
                    const unsigned from = win_kv8_from, rows = pos + n - win_kv8_from;
                    auto* k4 = reinterpret_cast<std::uint8_t*>(y.k8);
                    auto* v4 = reinterpret_cast<std::uint8_t*>(y.v8);
                    if (opt.decode_kv == DecodeKv::kv4)
                        acs::mirror_q4_bf16<Form::i4, 256>(y.k_cache, y.v_cache, from, rows, KW, k4, v4, y.k8_scale,
                                                           y.v8_scale, kv8_fail, stream);
                    else if (opt.decode_kv == DecodeKv::k8v4)
                        acs::mirror_q4_bf16<Form::k8v4, 256>(y.k_cache, y.v_cache, from, rows, KW, k4, v4, y.k8_scale,
                                                              y.v8_scale, kv8_fail, stream);
                    else if (opt.decode_kv == DecodeKv::fp4)
                        acs::mirror_q4_bf16<Form::fp4, 256>(y.k_cache, y.v_cache, from, rows, KW, k4, v4, y.k8_scale,
                                                            y.v8_scale, kv8_fail, stream);
                    else if (opt.decode_kv == DecodeKv::fp4_rne)
                        acs::mirror_q4_bf16<Form::fp4_rne, 256>(y.k_cache, y.v_cache, from, rows, KW, k4, v4, y.k8_scale,
                                                            y.v8_scale, kv8_fail, stream);
                    else
                        acs::mirror_i8g16_bf16(y.k_cache, y.v_cache, from, rows, KW, y.k8, y.v8, y.k8_scale, y.v8_scale,
                                               kv8_fail, stream);
                }
                if (split) {
                    namespace sd = attn_core::split_decode;
                    sd::Kv kv;
                    kv.k = y.k_cache;
                    kv.v = y.v_cache;
                    const auto read = decode_read(opt.decode_kv);
                    kv.shadow = {y.k8, y.v8, y.k8_scale, y.v8_scale, pos + n, KW, std::uint32_t(sd::shadow_form(read))};
                    sd::Args a{n, cfg.heads, cfg.kv_heads, pos, p.scale, q_in + D, 2U * D};
                    const auto window = kv_shadow_window();
                    a.bf16_head = window.head;
                    a.bf16_tail = opt.kv_bf16_tail.value_or(window.tail);
                    sd::attend<256, 6, kSplitTile>(a, qn, kv, read, split_ws, ctx, stream);
                }
                linear(y.o, ctx, proj, n, stream, wide, iu4);
            }
            if (fuse) {
                rmsnorm_fused(x, proj, y.post_norm, H, cfg.rms_eps, xn, n, xh_pre, stream);
            } else {
                STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{x, proj, x}));
                rmsnorm(x, y.post_norm, H, cfg.rms_eps, xn, n, stream);
            }
            if (pre) mlp_ready(y.gate, y.up, y.down, xn, gu, proj, n, stream, wide, iu4);
            else mlp(y.gate, y.up, y.down, xn, gu, proj, n, stream, wide, iu4);
            if (fuse && l + 1U < last) carry = proj;  // added by the next layer's input norm (a range end flushes it)
            else STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{x, proj, x}));
        }
        HipRowsOut out;
        if (mtp.ok && last == cfg.layers) {  // trunk hidden of every row for the MTP chain (same final norm as the logits path)
            rmsnorm(x, onorm, H, cfg.rms_eps, mtp.hpost, n, stream);
            out.hidden_post = mtp.hpost;
            out.hidden_pre = x;
        }
        if (want != LogitRows::none) {
            const unsigned score_start = want == LogitRows::last ? n - 1U : 0U;
            const unsigned m = grouped ? static_cast<unsigned>(packed.size()) : want == LogitRows::last ? 1U : n;
            // All rows of a wide window (quality-gate dumps): the head in 16-row slices (the arithmetic of the
            // last-row path) into wide_logits; top = the last row's argmax.
            float* lg = logits;
            if (m > kMaxRows) {
                if (!wide_logits) alloc0(&wide_logits, std::size_t(V) * std::max(kMaxRows, opt.prefill_rows) * 4U);
                lg = wide_logits;
            }
            if (grouped) {
                for (std::size_t i = 0; i < packed.size(); ++i) {
                    const auto& item = packed[i];
                    const auto row = std::size_t(item.row0) + item.rows - 1U;
                    rmsnorm(x + row * H, onorm, H, cfg.rms_eps, xn + i * H, 1U, stream);
                }
            } else {
                rmsnorm(x + std::size_t(score_start) * H, onorm, H, cfg.rms_eps, xn, m, stream);
            }
            for (unsigned r = 0; r < m; r += kMaxRows)
                linear(head, xn + std::size_t(r) * H, lg + std::size_t(r) * V, std::min(kMaxRows, m - r), stream, wide, iu4);
            if (m > kMaxRows) STRIX_HIP_LAUNCH(Rdna3Layout, argmax::mapped_status_kernel<<<1, 1024, 0, stream>>>(lg + std::size_t(m - 1U) * V, V, d_arg, pick.dev));
            else STRIX_HIP_LAUNCH(Rdna3Layout, argmax::mapped_status_kernel<<<m, 1024, 0, stream>>>(lg, V, d_arg, pick.dev));
            out.logits = lg;
            out.top = reinterpret_cast<const std::uint32_t*>(d_arg);
        }
        HK(hipGetLastError());
        if (defer) pending = n;
        else if (packed.empty() && last == stage_end) committed += n;
        return out;
    }

    void set_draft_rows(strix::spec::DraftRows* r) {
        if (r) {
            if (!mtp.ok) throw std::runtime_error("set_draft_rows: no MTP tensors loaded");
            if (head.fmt != kIu4Fmt || r->group() != kIu4DraftGroup || head.outputs != V || r->vocab() != V || r->rows() == 0)
                throw std::runtime_error("set_draft_rows: needs an IU4 lm_head and 16-row groups over the model vocabulary");
            if (r->capacity() > dmap_cap) {  // grow-only slot table
                if (d_dmap) { HK(hipStreamSynchronize(stream)); HK(hipFree(d_dmap)); d_dmap = nullptr; }
                alloc0(&d_dmap, std::size_t(r->capacity()) * 4U);
                dmap_cap = r->capacity();
            }
            if (r != drows) dcols = 0;  // another subset (or none) owned the compact head: lay it out again
        }
        drows = r;
    }
    // Gathers the subset's new slots (stream order). A subset that outgrows the compact layout gets a new column count and
    // every slot is gathered again (iu4_draft_head.hpp).
    void draft_rows_sync() {
        const auto& g = drows->groups();
        const std::uint32_t slots = drows->slots();
        std::uint32_t from = drows->materialised();
        if (dcols == 0 || std::size_t(slots) * kIu4DraftGroup > dcols) {
            dcols = iu4_draft_columns(drows->rows(), head.outputs);
            const std::size_t bytes = iu4_head_bytes(dcols, head.inputs);
            if (bytes > dhead_cap) {
                if (dhead) { HK(hipStreamSynchronize(stream)); HK(hipFree(dhead)); dhead = nullptr; }
                alloc0(&dhead, bytes);
                dhead_cap = bytes;
            }
            from = 0;
        }
        if (from < slots) {
            for (const Iu4Copy& c : iu4_group_gather(head.inputs, head.outputs, dcols, g, from, slots))
                HK(hipMemcpy2DAsync(dhead + c.dst, c.height > 1U ? c.dpitch : c.width, head.data + c.src, c.height > 1U ? c.spitch : c.width,
                                    c.width, c.height, hipMemcpyDeviceToDevice, stream));
            HK(hipMemcpyAsync(d_dmap + from, g.data() + from, std::size_t(slots - from) * 4U, hipMemcpyHostToDevice, stream));
        }
        drows->mark_materialised();
    }

    void load_mtp(const std::string& path) {
        if (mtp.ok) throw std::logic_error("load_mtp: already loaded");
        if (!slots.empty()) throw std::logic_error("load_mtp: load the MTP layer before configure_slots (slot caches)");
        if (lp.on) throw std::logic_error("load_mtp: the looped depth has no MTP chain (its drafter is calibrated per depth)");
        if (tp.on) throw std::logic_error("load_mtp: load the MTP layer before enable_tp (its cache is sliced there)");
        if (own_begin != 0U || own_end != cfg.layers) throw std::logic_error("load_mtp: needs the whole model on this rank");
        Loader loader(path);
        const std::string b = "blk." + std::to_string(cfg.layers) + ".";
        auto& y = mtp.blk;
        y.attn_norm = loader.load(b + "attn_norm");
        y.post_norm = loader.load(b + "post_attention_norm");
        y.gate = loader.load(b + "ffn_gate");
        y.up = loader.load(b + "ffn_up");
        y.down = loader.load(b + "ffn_down");
        y.q = loader.load(b + "attn_q");
        y.k = loader.load(b + "attn_k");
        y.v = loader.load(b + "attn_v");
        y.o = loader.load(b + "attn_output");
        y.qnorm = loader.load(b + "attn_q_norm");
        y.knorm = loader.load(b + "attn_k_norm");
        mtp.enorm = loader.load(b + "nextn.enorm");
        mtp.hnorm = loader.load(b + "nextn.hnorm");
        mtp.shnorm = loader.load(b + "nextn.shared_head_norm");
        mtp.eh = loader.load(b + "nextn.eh_proj");
        loader.ready(opt.quiet);
        mtp_bytes = 0;
        for (const Tensor* t : {&y.attn_norm, &y.post_norm, &y.gate, &y.up, &y.down, &y.q, &y.k, &y.v, &y.o, &y.qnorm, &y.knorm,
                                &mtp.enorm, &mtp.hnorm, &mtp.shnorm, &mtp.eh})
            mtp_bytes += t->bytes;
        for (const Tensor* t : {&y.attn_norm, &y.post_norm, &y.qnorm, &y.knorm, &mtp.enorm, &mtp.hnorm, &mtp.shnorm})
            if (t->fmt != 0U) throw std::runtime_error("MTP norms must be F32");
        if (mtp.eh.inputs != 2U * H || mtp.eh.outputs != H || y.q.outputs != 2U * QW || y.k.outputs != KW || y.gate.outputs != I)
            throw std::runtime_error("MTP tensor shapes do not match the trunk config");
        const std::size_t kb = std::size_t(opt.max_positions) * KW * 2U;
        alloc0(&y.k_cache, kb);
        alloc0(&y.v_cache, kb);
        const unsigned RS = scratch_rows();
        alloc0(&mtp.tA, std::size_t(kMaxRows) * H * 4U);
        alloc0(&mtp.tB, std::size_t(kMaxRows) * H * 4U);
        alloc0(&mtp.cat, std::size_t(kMaxRows) * 2U * H * 4U);
        alloc0(&mtp.mx, std::size_t(kMaxRows) * H * 4U);
        alloc0(&mtp.mxn, std::size_t(kMaxRows) * H * 4U);
        alloc0(&mtp.hpost, std::size_t(RS) * H * 4U);
        alloc0(&mtp.mlogits, std::size_t(kMaxRows) * V * 4U);
        alloc0(&mtp.ids, kMaxRows * 4U);
        alloc0(&mtp.top, kMaxRows * 4U);
        alloc0(&mtp.feed, HipEngine::kMtpFeedSlots * 4U);
        HK(hipHostMalloc(reinterpret_cast<void**>(&mtp.feed_host), HipEngine::kMtpFeedSlots * 4U, hipHostMallocDefault));
        mtp.ok = true;
        if (!opt.quiet) std::printf("mtp loaded %.2f GiB (blk.%u)\n", double(loader.total()) / double(1ULL << 30), cfg.layers);
    }

    // Same math as the CUDA MTP layer: cat(enorm(embed(tok)), hnorm(hidden)) -> eh_proj -> one full-attention block (own KV) ->
    // shared_head_norm -> trunk lm_head. Scratch of the trunk window (q_in, kk, vv, qn, ctx, gu, proj) is reused: calls are
    // stream-ordered between passes.
    // mtp_run split like a trunk attention layer (enable_tp with STRIX_TP_SPLIT_DRAFT): eh / o / down by the hidden
    // shares, q / k / v by kv heads (the MTP cache holds this rank's heads), gate / up by the mlp share, then the draft
    // head (subset or full) by column shares and the split argmax. 6 FP32 gathers per call (the q8_0 / bf16 consumers
    // read F32 rows). Every column / head / candidate is computed by one rank with the one-rank kernel; norms, adds,
    // embedding and concat are replicated: the drafts are the one-rank drafts.
    HipMtpOut mtp_run_tp(const int* ids, const float* hidden_dev, unsigned n, unsigned pos0, bool want_top, int* top) {
        auto& y = mtp.blk;
        float* slot = tp_slot();
        const unsigned nb = (n * H + 255U) / 256U;
        STRIX_HIP_LAUNCH(Rdna3Layout, core::embedding::embedding_rows_kernel<<<n, 256, 0, stream>>>(embd.data, embd.fmt, embd.row_bytes, H, ids, mtp.tA));
        rmsnorm(mtp.tA, mtp.enorm, H, cfg.rms_eps, mtp.mxn, n, stream);
        rmsnorm(hidden_dev, mtp.hnorm, H, cfg.rms_eps, mtp.tB, n, stream);
        STRIX_HIP_LAUNCH(Rdna3Layout, core::row_copy::concat_equal_rows_kernel<<<(n * H + 255U) / 256U, 256, 0, stream>>>(mtp.mxn, mtp.tB, mtp.cat, n, H));
        tp_part(mtp.eh, mtp.cat, tp.oc0, tp.ocn, slot, n);
        tp_join(tp.hid, n, mtp.mx);
        rmsnorm(mtp.mx, y.attn_norm, H, cfg.rms_eps, mtp.mxn, n, stream);
        tp_part(y.q, mtp.mxn, 2U * D * tp.hq0, 2U * D * tp.nq, q_in, n);
        tp_part(y.k, mtp.mxn, D * tp.kv0, D * tp.nkv, kk, n);
        tp_part(y.v, mtp.mxn, D * tp.kv0, D * tp.nkv, vv, n);
        attn_core::dense_decode::Params p{n, tp.nq, tp.nkv, 2U * D, cfg.rotary_dim, pos0, cfg.rms_eps,
                                          1.0F / std::sqrt(float(D)), cfg.rope_theta, true};
        attn_core::dense_decode::launch<256>(p, q_in, kk, vv, reinterpret_cast<const float*>(y.qnorm.data),
                                             reinterpret_cast<const float*>(y.knorm.data), qn, y.k_cache, y.v_cache, slot, stream);
        tp_join(tp.ctx, n, ctx);
        tp_part(y.o, ctx, tp.oc0, tp.ocn, slot, n);
        tp_join(tp.hid, n, proj);
        STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{mtp.mx, proj, mtp.mx}));
        rmsnorm(mtp.mx, y.post_norm, H, cfg.rms_eps, mtp.mxn, n, stream);
        tp_part_gate_up(y.gate, y.up, mtp.mxn, slot, n);
        tp_join(tp.mlp, n, gu);
        tp_part(y.down, gu, tp.oc0, tp.ocn, slot, n);
        tp_join(tp.hid, n, proj);
        STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{mtp.mx, proj, mtp.mx}));
        rmsnorm(mtp.mx, mtp.shnorm, H, cfg.rms_eps, mtp.mxn, n, stream);
        HipMtpOut o;
        if (want_top) {
            float* mine = tp.picks + std::size_t(tp.rank) * tp.pick_floats;
            if (drows) {  // subset head: this rank's 64-column blocks of the compact pack, argmax over the live rows only
                draft_rows_sync();
                Tensor w = head;
                w.data = dhead;
                w.outputs = dcols;
                w.bytes = iu4_head_bytes(dcols, head.inputs);
                const auto share = strix::pair::tp::split_units(dcols / 64U, tp.rates)[tp.rank];
                const unsigned c0 = share.begin * 64U, cn = share.size() * 64U, live = drows->rows();
                if (std::size_t(n) * cn > tp.slot_floats) throw std::runtime_error("mtp tp: draft share exceeds the slot");
                tp_cols(w, mtp.mxn, c0, cn, slot, cn, n);
                STRIX_HIP_LAUNCH(Rdna3Layout, tp_pick_kernel<<<n, 1024, 0, stream>>>(slot, live > c0 ? std::min(cn, live - c0) : 0U, cn, int(c0), mine));
                tp_gather(tp.picks, tp.pick_floats, std::size_t(n) * 8U);
                STRIX_HIP_LAUNCH(Rdna3Layout, tp_pick_join_kernel<<<1, 32, 0, stream>>>(tp.picks, tp.ranks, tp.pick_floats, n, tp.didx));
                STRIX_HIP_LAUNCH(Rdna3Layout, tp_draft_map_kernel<<<1, 32, 0, stream>>>(tp.didx, live, d_dmap, kIu4DraftGroup, n, top));
            } else if (!tp.head_split) {  // full head not splittable (non-IU4 or V % 64 != 0): the one-rank head on every
                // rank, as the target does (a split share would cover one 64-column unit only)
                linear(head, mtp.mxn, mtp.mlogits, n, stream, wide, iu4);
                STRIX_HIP_LAUNCH(Rdna3Layout, argmax::mapped_status_kernel<<<n, 1024, 0, stream>>>(mtp.mlogits, V, top, pick.dev));
            } else {  // full head: the trunk head's vocab shares
                tp_part(head, mtp.mxn, tp.hd0, tp.hdn, slot, n);
                STRIX_HIP_LAUNCH(Rdna3Layout, tp_pick_kernel<<<n, 1024, 0, stream>>>(slot, tp.hdn, tp.hdn, int(tp.hd0), mine));
                tp_gather(tp.picks, tp.pick_floats, std::size_t(n) * 8U);
                STRIX_HIP_LAUNCH(Rdna3Layout, tp_pick_join_kernel<<<1, 32, 0, stream>>>(tp.picks, tp.ranks, tp.pick_floats, n, top));
            }
            o.top = reinterpret_cast<const std::uint32_t*>(top);  // logits stay rank-local shares (not returned)
        }
        HK(hipGetLastError());
        o.hidden_pre = mtp.mx;
        o.hidden_post = mtp.mxn;
        return o;
    }

    HipMtpOut mtp_run(const std::uint32_t* next_tokens, const float* hidden_dev, unsigned n, unsigned pos0, bool want_top) {
        if (!mtp.ok) throw std::runtime_error("mtp_forward: no MTP tensors loaded");
        if (n < 1U || n > kMaxRows) throw std::invalid_argument("mtp_forward: rows must be 1..16");
        core::require_capacity(pos0, n, opt.max_positions);
        core::validate_token_ids(next_tokens, n, cfg.vocab);
        HK(hipMemcpyAsync(mtp.ids, next_tokens, n * 4U, hipMemcpyHostToDevice, stream));
        return mtp_layer(mtp.ids, hidden_dev, n, pos0, want_top, mtp.top);
    }
    // K/V-only MTP rows (MtpKvEngine): the layer of mtp_layer up to the K/V projections, then the shared prep kernel's k / v
    // blocks only (attn_core::dense_decode::launch_kv). Same projection calls on the same operands as mtp_layer, so the cache
    // bytes are the full step's. Nothing is read back and no output is produced.
    void mtp_kv(const std::uint32_t* next_tokens, const float* hidden_dev, unsigned n, unsigned pos0) {
        if (!mtp.ok) throw std::runtime_error("mtp_kv: no MTP tensors loaded");
        if (n < 1U || n > kMaxRows) throw std::invalid_argument("mtp_kv: rows must be 1..16");
        core::require_capacity(pos0, n, opt.max_positions);
        core::validate_token_ids(next_tokens, n, cfg.vocab);
        HK(hipMemcpyAsync(mtp.ids, next_tokens, n * 4U, hipMemcpyHostToDevice, stream));
        if (tp.on && tp.split_draft) {  // the K/V of a split layer live in rank-local heads: the full call, no head
            (void)mtp_run_tp(mtp.ids, hidden_dev, n, pos0, false, mtp.top);
            return;
        }
        auto& y = mtp.blk;
        STRIX_HIP_LAUNCH(Rdna3Layout, core::embedding::embedding_rows_kernel<<<n, 256, 0, stream>>>(embd.data, embd.fmt, embd.row_bytes, H, mtp.ids, mtp.tA));
        rmsnorm(mtp.tA, mtp.enorm, H, cfg.rms_eps, mtp.mxn, n, stream);
        rmsnorm(hidden_dev, mtp.hnorm, H, cfg.rms_eps, mtp.tB, n, stream);
        STRIX_HIP_LAUNCH(Rdna3Layout, core::row_copy::concat_equal_rows_kernel<<<(n * H + 255U) / 256U, 256, 0, stream>>>(mtp.mxn, mtp.tB, mtp.cat, n, H));
        linear(mtp.eh, mtp.cat, mtp.mx, n, stream, wide, iu4);
        rmsnorm(mtp.mx, y.attn_norm, H, cfg.rms_eps, mtp.mxn, n, stream);
        linear(y.k, mtp.mxn, kk, n, stream, wide, iu4);
        linear(y.v, mtp.mxn, vv, n, stream, wide, iu4);
        attn_core::dense_decode::Params p{n, cfg.heads, cfg.kv_heads, 2U * D, cfg.rotary_dim, pos0, cfg.rms_eps,
                                          1.0F / std::sqrt(float(D)), cfg.rope_theta, true};
        attn_core::dense_decode::launch_kv<256>(p, kk, vv, reinterpret_cast<const float*>(y.knorm.data), y.k_cache, y.v_cache, stream);
        HK(hipGetLastError());
    }
    // Device-fed chain step (one row, strix/spec/mtp_chain.hpp MtpFeedEngine): input id by value (in_host, passed as a kernel
    // argument: no host copy) or from feed slot in_slot (an earlier step's pick: < vocab, a failed pick wrote 0); the pick
    // goes to feed slot out_slot. Same layer launches and operands as mtp_run on that id.
    HipMtpOut mtp_fed(const std::uint32_t* in_host, unsigned in_slot, unsigned out_slot, const float* hidden_dev, unsigned pos,
                      bool want_top) {
        if (!mtp.ok) throw std::runtime_error("mtp_step_fed: no MTP tensors loaded");
        if (in_slot >= HipEngine::kMtpFeedSlots || out_slot >= HipEngine::kMtpFeedSlots)
            throw std::invalid_argument("mtp_step_fed: feed slot out of range");
        core::require_capacity(pos, 1U, opt.max_positions);
        const int* ids = mtp.feed + in_slot;
        if (in_host) {
            core::validate_token_ids(in_host, 1U, cfg.vocab);
            STRIX_HIP_LAUNCH(Rdna3Layout, core::row_copy::store_scalar_kernel<<<1, 1, 0, stream>>>(mtp.ids, int(*in_host)));
            ids = mtp.ids;
        }
        return mtp_layer(ids, hidden_dev, 1U, pos, want_top, mtp.feed + out_slot);
    }
    void mtp_feed_put(unsigned slot, const std::uint32_t* top_dev) {
        if (!mtp.ok || slot >= HipEngine::kMtpFeedSlots) throw std::invalid_argument("mtp_feed_put: no MTP tensors or bad slot");
        HK(hipMemcpyAsync(mtp.feed + slot, top_dev, 4U, hipMemcpyDeviceToDevice, stream));
    }
    void mtp_feed_read(unsigned n, std::uint32_t* host) {
        if (!mtp.ok || n > HipEngine::kMtpFeedSlots) throw std::invalid_argument("mtp_feed_read: no MTP tensors or bad count");
        HK(hipMemcpyAsync(mtp.feed_host, mtp.feed, std::size_t(n) * 4U, hipMemcpyDeviceToHost, stream));
        HK(hipStreamSynchronize(stream));
        pick.check("mtp_feed_read");
        std::memcpy(host, mtp.feed_host, std::size_t(n) * 4U);
    }
    // The MTP layer on n rows whose input ids are on the device (ids[n]); the pick of each row goes to top[n].
    // runs (mtp_slot_rows): attention of rows [row0, row0 + rows) at positions pos.. on that cache, one launch per run;
    // empty = one run of all n rows at pos0 on the selected cache.
    HipMtpOut mtp_layer(const int* ids, const float* hidden_dev, unsigned n, unsigned pos0, bool want_top, int* top,
                        std::span<const AttnRun> runs = {}) {
        if (tp.on && tp.split_draft) return mtp_run_tp(ids, hidden_dev, n, pos0, want_top, top);
        auto& y = mtp.blk;
        STRIX_HIP_LAUNCH(Rdna3Layout, core::embedding::embedding_rows_kernel<<<n, 256, 0, stream>>>(embd.data, embd.fmt, embd.row_bytes, H, ids, mtp.tA));
        rmsnorm(mtp.tA, mtp.enorm, H, cfg.rms_eps, mtp.mxn, n, stream);
        rmsnorm(hidden_dev, mtp.hnorm, H, cfg.rms_eps, mtp.tB, n, stream);
        STRIX_HIP_LAUNCH(Rdna3Layout, core::row_copy::concat_equal_rows_kernel<<<(n * H + 255U) / 256U, 256, 0, stream>>>(mtp.mxn, mtp.tB, mtp.cat, n, H));
        linear(mtp.eh, mtp.cat, mtp.mx, n, stream, wide, iu4);
        const unsigned nb = (n * H + 255U) / 256U;
        rmsnorm(mtp.mx, y.attn_norm, H, cfg.rms_eps, mtp.mxn, n, stream);
        linear(y.q, mtp.mxn, q_in, n, stream, wide, iu4);
        linear(y.k, mtp.mxn, kk, n, stream, wide, iu4);
        linear(y.v, mtp.mxn, vv, n, stream, wide, iu4);
        const AttnRun one[1] = {{0U, n, pos0, y.k_cache, y.v_cache}};
        for (const AttnRun& r : runs.empty() ? std::span<const AttnRun>(one) : runs) {
            const attn_core::dense_decode::Params p{r.rows, cfg.heads, cfg.kv_heads, 2U * D, cfg.rotary_dim, r.pos,
                                                    cfg.rms_eps, 1.0F / std::sqrt(float(D)), cfg.rope_theta, true};
            attn_core::dense_decode::launch<256>(p, q_in + std::size_t(r.row0) * 2U * QW, kk + std::size_t(r.row0) * KW,
                                                 vv + std::size_t(r.row0) * KW, reinterpret_cast<const float*>(y.qnorm.data),
                                                 reinterpret_cast<const float*>(y.knorm.data), qn + std::size_t(r.row0) * QW,
                                                 r.k, r.v, ctx + std::size_t(r.row0) * QW, stream);
        }
        linear(y.o, ctx, proj, n, stream, wide, iu4);
        STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{mtp.mx, proj, mtp.mx}));
        rmsnorm(mtp.mx, y.post_norm, H, cfg.rms_eps, mtp.mxn, n, stream);
        mlp(y.gate, y.up, y.down, mtp.mxn, gu, proj, n, stream, wide, iu4);
        STRIX_HIP_LAUNCH(Rdna3Layout, core::pointwise::elements_kernel<false><<<nb, 256, 0, stream>>>(n * H, core::pointwise::Add{mtp.mx, proj, mtp.mx}));
        rmsnorm(mtp.mx, mtp.shnorm, H, cfg.rms_eps, mtp.mxn, n, stream);  // mx (pre-norm block output) stays intact for 'pre'
        HipMtpOut o;
        if (want_top && drows) {  // draft-only subset head: the same IU4 bytes per column, compact out, ids mapped on the device
            draft_rows_sync();
            Tensor w = head;
            w.data = dhead;
            w.outputs = dcols;
            w.bytes = iu4_head_bytes(dcols, head.inputs);
            linear(w, mtp.mxn, mtp.mlogits, n, stream, wide, iu4);
            STRIX_HIP_LAUNCH(Rdna3Layout, argmax::subset_mapped_status_kernel<<<n, 1024, 0, stream>>>(mtp.mlogits, drows->rows(), dcols, d_dmap, kIu4DraftGroup, top, pick.dev));
            o.logits = mtp.mlogits;
            o.top = reinterpret_cast<const std::uint32_t*>(top);
        } else if (want_top) {
            linear(head, mtp.mxn, mtp.mlogits, n, stream, wide, iu4);
            STRIX_HIP_LAUNCH(Rdna3Layout, argmax::mapped_status_kernel<<<n, 1024, 0, stream>>>(mtp.mlogits, V, top, pick.dev));
            o.logits = mtp.mlogits;
            o.top = reinterpret_cast<const std::uint32_t*>(top);
        }
        HK(hipGetLastError());
        o.hidden_pre = mtp.mx;
        o.hidden_post = mtp.mxn;
        return o;
    }
};

HipEngine::HipEngine() : p_(std::make_unique<Impl>()) {}
HipEngine::~HipEngine() = default;

std::unique_ptr<HipEngine> HipEngine::from_gguf(const std::string& path, const HipEngineOptions& opt) {
    std::unique_ptr<HipEngine> e(new HipEngine());
    e->p_->opt = opt;
    e->p_->load(path);
    return e;
}
const Config& HipEngine::config() const { return p_->cfg; }
std::uint32_t HipEngine::vocab() const { return p_->V; }
std::uint32_t HipEngine::prefill_rows() const { return std::max(kMaxRows, p_->opt.prefill_rows); }
std::uint32_t HipEngine::committed() const { return p_->committed; }
std::uint64_t HipEngine::weight_bytes() const { return p_->pass_weight_bytes; }
std::uint64_t HipEngine::head_weight_bytes() const { return p_->head.bytes; }
std::uint64_t HipEngine::mtp_weight_bytes() const { return p_->mtp_bytes; }
std::uint64_t HipEngine::state_bytes_per_pass() const { return 2ULL * p_->sb * p_->n_gdn; }
std::uint32_t HipEngine::kv_bytes_per_position() const { return std::uint32_t(p_->kv_pos_bytes); }
void HipEngine::reset() { p_->reset_state(); }
std::string HipEngine::load_loop_adapter(const core::LoopPlan& plan, const core::LoopAdapterPack& pack,
                                         const core::ThinkingRows& thinking) {
    return p_->load_loop_adapter(plan, pack, thinking);
}
bool HipEngine::looped() const { return p_->lp.on; }
void HipEngine::configure_slots(std::uint32_t slots) { p_->configure_slots(slots); }
void HipEngine::reset_slot(std::uint32_t slot) { p_->reset_slot(slot); }
void HipEngine::release_slot(std::uint32_t slot) { p_->release_slot(slot); }
void HipEngine::forward_slots(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> tokens,
                              std::uint32_t eager, std::span<std::uint32_t> top) {
    p_->forward_slots(groups, tokens, eager, top);
}
void HipEngine::commit_slots(std::span<const std::uint32_t> keep) { p_->commit_slots(keep); }
void HipEngine::read_slot_logits(std::uint32_t row, std::span<float> logits) const {
    if (row < p_->score_first || row >= p_->score_rows || logits.size() != p_->V)
        throw std::invalid_argument("invalid packed Qwen score row");
    std::size_t score = row - p_->score_first;
    if (p_->score_prompt_count != 0U) {
        const auto ends = std::span(p_->score_prompt_ends).first(p_->score_prompt_count);
        const auto it = std::ranges::find(ends, row);
        if (it == ends.end()) throw std::invalid_argument("invalid grouped Qwen prompt score row");
        score = static_cast<std::size_t>(it - ends.begin());
    }
    auto out = p_->slot_out;
    out.logits += score * p_->V;
    read_logits(out, 1, logits.data());
}
HipRowsOut HipEngine::slot_rows() const { return p_->slot_out; }
std::uint32_t HipEngine::slot_prompt_rows() const { return p_->slot_prompt_rows(); }
std::uint32_t HipEngine::slot_group_rows() const { return p_->slot_group_rows(); }
void HipEngine::select_mtp_slot(std::uint32_t slot) { p_->select_mtp_slot(slot); }
void HipEngine::mtp_slot_rows(const MtpSlotRow* rows, std::uint32_t n, bool post) { p_->mtp_slot_rows(rows, n, post); }
std::uint32_t* HipEngine::mtp_round_feed() { return p_->mtp_round_feed(); }
void HipEngine::mtp_round_read(std::uint32_t n, std::uint32_t* host) { p_->mtp_round_read(n, host); }
HipRowsOut HipEngine::forward_rows(const std::uint32_t* t, std::uint32_t rows, LogitRows want) { return p_->run(t, rows, want, true); }
HipRowsOut HipEngine::forward_commit(const std::uint32_t* t, std::uint32_t rows, LogitRows want) { return p_->run(t, rows, want, false); }
HipRowsOut HipEngine::forward_range(std::uint32_t first, std::uint32_t last, const std::uint32_t* t, std::uint32_t rows, LogitRows want) {
    return p_->run_range(first, last, t, rows, want, false);
}
std::uint32_t HipEngine::layer_begin() const { return p_->own_begin; }
std::uint32_t HipEngine::layer_end() const { return p_->own_end; }
float* HipEngine::hidden_rows() const { return p_->x; }
std::size_t HipEngine::hidden_row_bytes() const { return std::size_t(p_->H) * sizeof(float); }
void HipEngine::export_hidden(float* host, std::uint32_t rows) const {
    if (rows < 1U || rows > prefill_rows()) throw std::invalid_argument("export_hidden: rows outside the window");
    HK(hipMemcpyAsync(host, p_->x, std::size_t(rows) * hidden_row_bytes(), hipMemcpyDeviceToHost, p_->stream));
    HK(hipStreamSynchronize(p_->stream));
}
void HipEngine::import_hidden(const float* host, std::uint32_t rows) const {
    if (rows < 1U || rows > prefill_rows()) throw std::invalid_argument("import_hidden: rows outside the window");
    HK(hipMemcpyAsync(p_->x, host, std::size_t(rows) * hidden_row_bytes(), hipMemcpyHostToDevice, p_->stream));
}
void* HipEngine::stream_handle() const { return static_cast<void*>(p_->stream); }

void HipEngine::commit(std::uint32_t k) {
    auto& p = *p_;
    if (!p.pending) throw std::logic_error("commit without a pending window");
    if (k > p.pending) throw std::invalid_argument("commit(k): k > rows");
    if (k < p.pending) {
        p.rollback(k);
    } else {  // all rows accepted: the spare holds the window's final GDN state
        p.gdn_buf.accept_all();
        p.point_gdn_layers();
    }
    p.committed += k;
    p.pending = 0;
}
void HipEngine::read_top(const HipRowsOut& o, std::uint32_t rows, std::uint32_t* host) const {
    HK(hipMemcpyAsync(host, o.top, rows * 4U, hipMemcpyDeviceToHost, p_->stream));
    HK(hipStreamSynchronize(p_->stream));
    p_->pick.check("read_top");
}
void HipEngine::read_logits(const HipRowsOut& o, std::uint32_t rows, float* host) const {
    HK(hipMemcpyAsync(host, o.logits, std::size_t(rows) * p_->V * 4U, hipMemcpyDeviceToHost, p_->stream));
    HK(hipStreamSynchronize(p_->stream));
}
void HipEngine::set_stage(std::uint32_t first, std::uint32_t last) {
    auto& p = *p_;
    if (p.tp.on) throw std::logic_error("set_stage: tensor-parallel decode is on (the caches hold this rank's heads only)");
    if (first >= last || first < p.own_begin || last > p.own_end) throw std::invalid_argument("set_stage: range outside the owned layers");
    if (p.pending) throw std::logic_error("set_stage: a deferred window is pending");
    p.stage_begin = first; p.stage_end = last;
}
std::size_t HipEngine::state_bytes(std::uint32_t first, std::uint32_t last) const {
    const auto& p = *p_;
    if (p.tp.on) throw std::logic_error("state_bytes: tensor-parallel decode is on (the caches hold this rank's heads only)");
    if (first >= last || first < p.own_begin || last > p.own_end) throw std::invalid_argument("state_bytes: range outside the owned layers");
    std::size_t total = 0;
    for (auto l = first; l < last; ++l)
        total += p.gdn_index[l] != ~0U ? p.sb + p.cb : 2U * std::size_t(p.committed) * p.KW * 2U;
    return total;
}
void HipEngine::export_state(std::uint32_t first, std::uint32_t last, void* host) const {
    auto& p = *p_;
    if (p.tp.on) throw std::logic_error("export_state: tensor-parallel decode is on (the caches hold this rank's heads only)");
    if (p.pending) throw std::logic_error("export_state: a deferred window is pending");
    auto* out = static_cast<std::byte*>(host);
    const auto copy = [&](const void* d, std::size_t bytes) {
        HK(hipMemcpyAsync(out, d, bytes, hipMemcpyDeviceToHost, p.stream)); out += bytes; };
    (void)state_bytes(first, last);   // range check
    for (auto l = first; l < last; ++l) {
        const auto& y = p.L[l];
        if (p.gdn_index[l] != ~0U) { copy(p.gdn_buf.committed_at(std::size_t(p.gdn_index[l]) * p.sb / 4U), p.sb); copy(y.conv_state, p.cb); }
        else { const auto kv = std::size_t(p.committed) * p.KW * 2U; copy(y.k_cache, kv); copy(y.v_cache, kv); }
    }
    HK(hipStreamSynchronize(p.stream));
}
void HipEngine::import_state(std::uint32_t first, std::uint32_t last, std::uint32_t positions, const void* host) {
    auto& p = *p_;
    if (p.tp.on) throw std::logic_error("import_state: tensor-parallel decode is on (the caches hold this rank's heads only)");
    if (p.pending) throw std::logic_error("import_state: a deferred window is pending");
    if (positions != p.committed) throw std::invalid_argument("import_state: positions differ from this rank's committed count");
    const auto* in = static_cast<const std::byte*>(host);
    const auto copy = [&](void* d, std::size_t bytes) {
        HK(hipMemcpyAsync(d, in, bytes, hipMemcpyHostToDevice, p.stream)); in += bytes; };
    (void)state_bytes(first, last);   // range check
    for (auto l = first; l < last; ++l) {
        auto& y = p.L[l];
        if (p.gdn_index[l] != ~0U) { copy(p.gdn_buf.committed_at(std::size_t(p.gdn_index[l]) * p.sb / 4U), p.sb); copy(y.conv_state, p.cb); }
        else { const auto kv = std::size_t(p.committed) * p.KW * 2U; copy(y.k_cache, kv); copy(y.v_cache, kv); }
    }
    p.vt_valid = 0;   // imported V rows: the V^T copy is rebuilt from the cache by the next wide window
    p.kv8_valid = 0;  // and the Int8G16 shadow by the next window
    HK(hipStreamSynchronize(p.stream));
}
void HipEngine::bench_seek(std::uint32_t pos) {
    if (pos > p_->opt.max_positions) throw std::invalid_argument("bench_seek beyond max_positions");
    p_->committed = pos;
    p_->pending = 0;
}
void HipEngine::enable_tp(std::uint32_t rank, const std::vector<double>& rates, TpGather gather, bool full_logits) {
    p_->enable_tp(rank, rates, gather, full_logits);
}
bool HipEngine::tp_on() const { return p_->tp.on; }
std::string HipEngine::tp_receipt() const { return p_->tp.receipt; }
void HipEngine::sync() const { HK(hipStreamSynchronize(p_->stream)); }

void HipEngine::load_mtp(const std::string& path) { p_->load_mtp(path); }
bool HipEngine::has_mtp() const { return p_->mtp.ok; }
void HipEngine::set_draft_rows(strix::spec::DraftRows* rows) { p_->set_draft_rows(rows); }
bool HipEngine::has_mtp_layer(const std::string& path) {
    const auto info = gguf::read_file(path);
    std::uint64_t layers = 0;
    for (const auto& t : info.tensors)
        if (t.name.rfind("blk.", 0) == 0) layers = std::max<std::uint64_t>(layers, std::strtoull(t.name.c_str() + 4, nullptr, 10) + 1U);
    if (layers == 0) return false;
    const std::string eh = "blk." + std::to_string(layers - 1U) + ".nextn.eh_proj.weight";
    for (const auto& t : info.tensors)
        if (t.name == eh) return true;
    return false;
}
HipMtpOut HipEngine::mtp_forward(const std::uint32_t* t, const float* hidden_dev, std::uint32_t rows, std::uint32_t pos0, bool want_top) {
    return p_->mtp_run(t, hidden_dev, rows, pos0, want_top);
}
void HipEngine::mtp_kv(const std::uint32_t* t, const float* hidden_dev, std::uint32_t rows, std::uint32_t pos0) {
    p_->mtp_kv(t, hidden_dev, rows, pos0);
}
HipMtpOut HipEngine::mtp_step_fed(const std::uint32_t* in_host, std::uint32_t in_slot, std::uint32_t out_slot, const float* hidden_dev,
                                  std::uint32_t pos, bool want_top) {
    return p_->mtp_fed(in_host, in_slot, out_slot, hidden_dev, pos, want_top);
}
void HipEngine::mtp_feed_put(std::uint32_t slot, const std::uint32_t* top_dev) { p_->mtp_feed_put(slot, top_dev); }
void HipEngine::mtp_feed_read(std::uint32_t n, std::uint32_t* host) const { p_->mtp_feed_read(n, host); }
float* HipEngine::alloc_f32(std::size_t n) const {
    float* q = nullptr;
    HK(hipMalloc(&q, n * sizeof(float)));
    return q;
}
void HipEngine::free_f32(float* q) const { (void)hipFree(q); }
void HipEngine::copy_f32_async(float* dst, const float* src, std::size_t n) const {
    HK(hipMemcpyAsync(dst, src, n * sizeof(float), hipMemcpyDeviceToDevice, p_->stream));
}

}  // namespace strix::qwen35
