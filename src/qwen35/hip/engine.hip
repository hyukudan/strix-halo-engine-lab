#include "engine_impl.hpp"
#include "strix/profile/decline.hpp"
#include <iostream>

#include "../../attn_core/dense_decode_flash.hpp"
#include "../../attn_core/cache_shadow.hpp"
#include "../../attn_core/split_decode.hpp"
#include "decode_attn_core_hip.hpp"
#include "../../core/dense_linear.hpp"
#include "../../core/hip_range_weight_loader.hpp"
#include "../../core/hip_row_compaction.hpp"
#include "../../core/dense_linear_iu4.hpp"
#include "../../core/a4_tiles.hpp"
#include "../../core/iu4a4_dense.hpp"
#include "strix/lowprec/capability.hpp"
#include "../../core/null_perturb.hpp"
#include "../../core/f16_dense_iu4.hpp"
#include "../../core/f16_dense_q8a8.hpp"
#include "../../core/embedding_rows_hip.hpp"
#include "../../core/head_argmax_mapped_hip.hpp"
#include "../../core/decode_readback_hip.hpp"
#include "../../core/row_copy_device.hpp"
#include "../../ops/a8/a8_quant_device.hpp"
#include "../../ops/glu/glu_device.hpp"
#include "../../ops/norm/norm_device.hpp"
#include "../../ops/norm/row_reduction.hpp"
#include "strix/pair/handshake_hip.hpp"
#include "strix/vision/image_prompt.hpp"
#include "strix/pair/loop_adapter.hpp"
#include "strix/qwen35/mtp/dense_weights.hpp"
#include "strix/owned_layer_ordinals.hpp"

namespace strix::qwen35 {

namespace {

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

struct SiluMul : ops::glu::NativeUnclamped {};

}  // namespace

namespace hip_engine_detail {

attn_core::split_decode::Read decode_read(DecodeKv kv) {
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
using namespace strix;
namespace dl = core::dense_linear;
namespace wd = core::weight_decode;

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
        total_ = core::loop_bytes::add(total_, r.bytes);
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
bool wide_ok(const Tensor& t, const WideScratch& wide) { return wide.codes && t.fmt == 8U && t.inputs % 128U == 0U && t.outputs % 16U == 0U; }
// out[r][o] for rows > 16 from already quantized activations (codes / deltas in wide).
void wide_dense(const Tensor& w, float* out, unsigned rows, hipStream_t s, const WideScratch& wide) {
    namespace q = core::f16_dense_tall::q8a8;
    q::View v{};
    v.weight = w.data; v.codes = wide.codes; v.deltas = wide.deltas; v.out = out;
    v.row_bytes = std::uint32_t(w.row_bytes); v.k_bytes = 0U; v.in = w.inputs; v.count = w.outputs; v.rows = rows;
    v.x_stride = w.inputs; v.out_stride = w.outputs; v.accumulate = 0U;
    if (!q::supported(v)) throw std::runtime_error("q8a8 view not supported");
    const unsigned form = q::form_for();
    if (q::waves_of(v, 0U, form) == 16U) q::launch_form<16>(v, form, s);
    else q::launch_form<8>(v, form, s);
}
void wide_quant(const float* x, unsigned inputs, unsigned rows, hipStream_t s, const WideScratch& wide) {
    STRIX_HIP_LAUNCH(Rdna3Layout, ops::a8::quantize_codes_deltas_kernel<<<dim3((inputs / 32U + 7U) / 8U, rows), 256, 0, s>>>(x, inputs, wide.codes, wide.deltas));
}
// ---- IU4 g64 pack (ggml type 200): shared W4A16 core, third dense weight format -----------------------------------------
// FP16 activation rows and F32 gate / up rows of the 16-row windows; non-owning view, the engine Impl owns the allocations.
// rows: their row capacity (16, or the EXACT wide window rounded up to dense_iu4::kWideRows).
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
// The adapter B matrices are BF16. Keep the store path's row splits and add only after the wave reduction.
void linear_add(const Tensor& w, const float* x, float* out, unsigned rows, hipStream_t s) {
    core::dense_row_sweeps(rows, [&](unsigned r, unsigned count) {
        dispatch_rows<wd::Format::bf16, dl::Epilogue::accumulate>(
            count, w, w, x + std::size_t(r) * w.inputs, out + std::size_t(r) * w.outputs, s);
    });
}
// STRIX_LOOP_LORA_GROUP (default on; 0 = one A launch per site): a one-row looped window runs the A projections of the
// adapter sites that read the layer's input norm as ONE stacked launch (strix/core/loop_lora_group.hpp). Same weights,
// same per-output sums, same bits; two launches fewer per adapter layer visit.
bool loop_lora_group(unsigned rows) {
    // Record the default-on one-row policy in the lever inventory. Wider
    // windows require a user-supplied 1 even when that policy defaults on.
    static const bool on = strix::envcfg::flag("STRIX_LOOP_LORA_GROUP", true);
    // The same value parsed default-off: only an explicit 1 widens grouping past one row.
    static const bool multi = strix::envcfg::parse_flag(strix::envcfg::lookup_unrecorded("STRIX_LOOP_LORA_GROUP"), false);
    return rows == 1U ? on : multi;  // multi-row is explicit until device identity is established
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
    const bool any_a4 = a4_ok(g, wide) || a4_ok(u, wide) || a4_ok(d, wide);
    const bool wide_glu = rows > 16U && !any_a4 && !wide_ok(g, wide) && wide_iu4_ok(g, wide, rows) && wide_iu4_ok(u, wide, rows) &&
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
    if (fuse && !any_a4 && rows > 16U && !wide_ok(g, wide) && wide_iu4_ok(g, wide, rows) && wide_iu4_ok(u, wide, rows) && wide_iu4_ok(d, wide, rows) &&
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
    } else if (rows > 16U && (a4_ok(g, wide) || a4_ok(u, wide))) {
        linear(g, x, wide.g, rows, s, wide, iu4);
        linear(u, x, wide.u, rows, s, wide, iu4);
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

}  // namespace hip_engine_detail

// IU4 pack of the columns `segs` of w in local order: the same 128-byte tiles (16 columns x 16 k, K-major) and scale
// rows as the full pack, so every column's arithmetic is the full pack's (the kernel addresses tiles by N).
Tensor HipEngine::Impl::tp_repack(const Tensor& w, const std::vector<strix::pair::tp::Segment>& segs) {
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

// STRIX_DENSE_A4W4: activation operand of one window (rows x maxin) and the rotated copy of every wide-eligible IU4
// layer projection (requantised on the device from the resident g64 pack; the pack stays for decode / exact paths).
void HipEngine::Impl::load_a4(unsigned rows, unsigned maxin,
             const std::optional<weight::PrefillAllocation>& allocation) {
    namespace ad = core::iu4a4_dense;
    alloc0(&wide.a4.codes, ad::act_code_bytes(rows, maxin));
    alloc0(&wide.a4.u, ad::act_u_bytes(rows, maxin));
    alloc0(&wide.a4.base, ad::act_base_bytes(rows));
    const auto t0 = std::chrono::steady_clock::now();
    std::size_t bytes = 0;
    unsigned count = 0;
    const core::LayerSet on = allocation ? core::LayerSet{} : a4w4_layers(cfg.layers);
    unsigned layers = 0;
    for (unsigned l = own_begin; l < own_end; ++l) {
        if (!allocation && !on.test(l)) continue;
        auto& y = L[l];
        const struct { Tensor* tensor; std::string_view name, role; } sites[] = {
            {&y.gate, "ffn_gate.weight", "ffn"}, {&y.up, "ffn_up.weight", "ffn"}, {&y.down, "ffn_down.weight", "ffn"},
            {&y.qkv, "attn_qkv.weight", "gdn_in"}, {&y.z, "attn_gate.weight", "gdn_in"}, {&y.out, "ssm_out.weight", "gdn_out"},
            {&y.q, "attn_q.weight", "attention_in"}, {&y.k, "attn_k.weight", "attention_in"}, {&y.v, "attn_v.weight", "attention_in"}, {&y.o, "attn_output.weight", "attention_out"},
        };
        const unsigned before = count;
        for (const auto& [t, name, role] : sites) {
            constexpr auto width = weight::PrefillAllocation::Width::four;
            if (allocation && !(allocation->admits(l, {name}, width) || allocation->admits_class(l, role, width))) continue;
            if (!t->data || t->fmt != kIu4Fmt || !ad::supported(t->inputs, t->outputs)) continue;
            HK(hipMalloc(&t->a4, ad::weight_code_bytes(t->inputs, t->outputs)));
            HK(hipMalloc(&t->a4_step, ad::weight_step_bytes(t->inputs, t->outputs)));
            const auto* scale = reinterpret_cast<const std::uint16_t*>(t->data + core::dense_iu4::packed_bytes(t->outputs, t->inputs));
            ad::enqueue_requantise(t->data, scale, t->inputs, t->outputs, t->a4, t->a4_step, nullptr);
            HK(hipGetLastError());
            bytes += ad::weight_code_bytes(t->inputs, t->outputs) + ad::weight_step_bytes(t->inputs, t->outputs);
            ++count;
        }
        layers += count != before ? 1U : 0U;
    }
    HK(hipDeviceSynchronize());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "qwen35-hip: A4W4 rotated weights: %u tensors in %u layers, %.2f GiB, %.0f ms\n", count, layers,
                 double(bytes) / double(1ULL << 30), ms);
}

void HipEngine::Impl::allocate_recurrent(unsigned count) {
    const session::RecurrentStateShape gdn_shape{count, std::uint64_t{GH} * cfg.gdn_key_dim * cfg.gdn_value_dim,
                                                 GC, cfg.gdn_conv_kernel, GH};
    const session::RecurrentStateFormat gdn_format{.matrix_spare = true, .conv_bytes = sizeof(std::uint16_t),
                                                   .conv_backup = true, .replay_rows = opt.packed_rows};
    const session::RecurrentSlotLayout gdn_layout(gdn_shape, gdn_format, 1U, session::SlotPlacement::slot_major);
    if (count != 0U && (gdn_layout.layer_bytes(session::RecurrentPiece::matrix) != sb ||
                        gdn_layout.layer_bytes(session::RecurrentPiece::conv) != cb))
        throw std::logic_error("GDN state layout differs from the kernels' layer stride");
    // Build the replacement before changing any live views. A fresh loop binding can
    // enlarge the committed, shadow and replay planes after the physical trunk was loaded.
    core::RecurrentSlotStoreHip store(gdn_layout);
    const auto recurrent = store.lane<float, std::uint16_t, float>(0U);
    std::uint16_t* samples = nullptr;
    if (round_mode && count) {
        const auto bytes = count * qkv_round_stride() * sizeof(std::uint16_t);
        HK(hipMalloc(&samples, bytes));
        std::unique_ptr<void, LoopData::DeviceFree> guard(samples);
        HK(hipMemset(samples, 0, bytes));
        (void)guard.release();
    }
    if (conv_samples) (void)hipFree(conv_samples);
    if (checkpoints) (void)hipFree(checkpoints);
    checkpoints = nullptr;
    checkpoint_rows = 0;
    conv_samples = samples;
    lone_state = std::move(store);
    n_gdn = count;
    gdn_all = recurrent.matrix;
    bak_state = recurrent.matrix_spare;
    conv_all = recurrent.conv;
    bak_conv = recurrent.conv_backup;
    raw_qkv = recurrent.replay_qkv;
    raw_beta = recurrent.replay_beta;
    raw_gate = recurrent.replay_gate;
    gdn_buf = core::WindowStateBuffers<float>(gdn_all, bak_state);
}

void HipEngine::Impl::load(const std::string& path) {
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
    probe_hw_queues_if_enabled(stream);
    if (own_begin == 0U) embd = loader.load("token_embd");
    if (own_end == cfg.layers) { onorm = loader.load("output_norm"); head = loader.load("output"); }
    L.assign(cfg.layers, Layer{});
    layer_bytes.resize(cfg.layers);
    {  // GDN state only for this rank's layers (strix/owned_layer_ordinals.hpp)
        auto gdn = owned_layer_ordinals(cfg.layers, own_begin, own_end,
                                        [&](std::uint32_t l) { return cfg.kind(l) == LayerKind::gated_delta_net; });
        gdn_index = std::move(gdn.ordinal);
        n_gdn = gdn.count;
    }
    using core::loop_bytes::mul;
    sb = mul(mul(GH, cfg.gdn_key_dim), mul(cfg.gdn_value_dim, sizeof(float)));
    cb = mul(mul(GC, cfg.gdn_conv_kernel), sizeof(std::uint16_t));
    const auto rollback = hip_gdn_rollback();
    if (rollback == 1) round_mode = session::RollbackMode::replay;
    if (rollback == 2) round_mode = session::RollbackMode::tape;
    allocate_recurrent(n_gdn);
    for (unsigned l = 0; l < cfg.layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        auto& y = L[l];
        if (l < own_begin || l >= own_end) continue;  // another rank's layer: no weights, KV or state used here
        const auto before = loader.total();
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
            const auto kb = mul(opt.max_positions, mul(KW, sizeof(std::uint16_t)));
            alloc0(&y.k_cache, kb);
            alloc0(&y.v_cache, kb);
            kv_pos_bytes = core::loop_bytes::add(kv_pos_bytes, mul(KW, 2U * sizeof(std::uint16_t)));
            if (decode_kv_shadow(opt.decode_kv)) {
                namespace cs = strix::attn::cache_shadow;
                const auto form = attn_core::split_decode::shadow_form(decode_read(opt.decode_kv));
                const std::size_t rows = opt.max_positions, scales = rows * (KW / cs::group) * sizeof(std::uint16_t);
                alloc0(&y.k8, rows * cs::code_bytes(cs::plane_form(form, false), KW));
                alloc0(&y.v8, rows * cs::code_bytes(cs::plane_form(form, true), KW));
                alloc0(&y.k8_scale, scales);
                alloc0(&y.v8_scale, scales);
                kv_pos_bytes = core::loop_bytes::add(kv_pos_bytes, cs::shadow_bytes(form, 1U, KW));
            }
        }
        layer_bytes[l] = {loader.total() - before, gdn_index[l] != ~0U};
    }
    if (kv_pos_bytes > std::numeric_limits<std::uint32_t>::max())
        throw std::overflow_error("KV bytes per position overflow");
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
    core_group = decode_attn_core::route_group(opt.decode_attn_core, D, cfg.heads, cfg.kv_heads, false);
    if (core_group && !decode_attn_core::available()) core_group = 0;  // packed decode off: dense_decode kept
    if (opt.decode_attn_core && !opt.quiet)
        std::printf("%s: %s (head_dim %u, %u / %u heads)\n", decode_attn_core::kIdentity,
                    core_group ? "on" : "not served (geometry or packed decode off), dense_decode kept", D, cfg.heads, cfg.kv_heads);
    if (core_group) {
        core_ws_floats = decode_attn_core::workspace_floats(cfg.heads);
        alloc0(&core_ws, core_ws_floats * 4U);
        alloc0(&core_fail, 4U);
        alloc0(&core_zero, std::size_t(decode_attn_core::kDim) * 2U);
        core_fill_cus = decode_attn_core::split_fill_cus();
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
            opt.slot_group_rows <= opt.packed_rows)
            opt.slot_group_rows = 0;
        if (!opt.quiet && opt.prefill_rows != requested)
            std::printf("prefill windows: %u -> %u rows (EXACT wide windows need IU4 dense projections; a format %u tensor is loaded)\n",
                        requested, opt.prefill_rows, other->fmt);
    }
    int graph_device = 0;
    hipDeviceProp_t graph_props{};
    HK(hipGetDevice(&graph_device));
    HK(hipGetDeviceProperties(&graph_props, graph_device));
    graph_arch = graph_props.gcnArchName;
    const unsigned RS = scratch_rows();
    // Captured FFN stages own addresses into this allocation and the layer
    // weights from the same load. Slot growth only replaces sequence state.
    ++ffn_workspace_generation;
    auto fm = [&](float** p, std::size_t n) { alloc0(p, n * RS * 4U); };
    fm(&x, H); fm(&xn, H); fm(&qkv, GC); fm(&z, GV); fm(&beta, GH); fm(&gate, GH); fm(&core, GV); fm(&proj, H);
    fm(&q_in, 2U * QW); fm(&kk, KW); fm(&vv, KW); fm(&qn, QW); fm(&ctx, QW); fm(&gu, I); alloc0(&logits, std::size_t(V) * opt.packed_rows * 4U);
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
        const auto allocation = ::strix::qwen::prefill_lowbit::from_environment(opt.prefill_allocation);
        if (allocation) {
            const auto caps = lowprec::capabilities(lowprec::device_for_gfx(graph_arch));
            if (caps.family == lowprec::InstructionFamily::rdna_wmma && caps.supports(lowprec::MatrixClass::iu4))
                load_a4(RS, unsigned(maxin), allocation);
        } else if (a4w4_on()) {
            load_a4(RS, unsigned(maxin), std::nullopt);
        }
        // flash attention of the wide windows: geometry the shared adapter is instantiated for (Dim 256, GQA group 6)
        if (!opt.loop_adapter && D == 256U && cfg.heads == 6U * cfg.kv_heads) {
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
    alloc0(&d_arg, opt.packed_rows * 4U);
    pick.init();
    // Screened LM head: bit-exact (EXACT) Q8_0 identity-transform binding for greedy decode
    // (default-on; STRIX_QWEN_SCREENED_LM_HEAD=0 or STRIX_SCREENED_HEAD=0 disables).
    if (own_end == cfg.layers) {
        const auto* legacy = strix::envcfg::text("STRIX_QWEN_SCREEN_HEAD_4BIT");
        if (legacy && std::string_view(legacy) == "1")
            std::fprintf(stderr, "STRIX_QWEN_SCREEN_HEAD_4BIT=1 ignored: 4-bit plane dispatch is not bound in Qwen3.5 HIP\n");
    }
    const bool screen_requested = own_end == cfg.layers &&
        strix::envcfg::flag("STRIX_QWEN_SCREENED_LM_HEAD", true) && core::screened_head_plan::enabled();
    const bool rot_requested = own_end == cfg.layers && qwen35::Qwen35RotHead::enabled();
    if (rot_requested) {
        qwen35::Qwen35RotHead::require_profile(opt.profile);
        if (!screen_requested) {
            std::fprintf(stderr, "STRIX_QWEN_SCREEN_HEAD_ROT=1 ignored: screened head disabled\n");
        } else if (!qwen35::Qwen35RotHead::admits_device(
                       true, opt.profile, own_end == cfg.layers, tp.slots != nullptr,
                       head.fmt, H, V, head.bytes, graph_arch, graph_props.warpSize)) {
            strix::profile::record_decline({"STRIX_QWEN_SCREEN_HEAD_ROT", "1", "0",
                strix::profile::DeclineOrigin::load, graph_arch,
                "requires TURBO, gfx1151 wave32 and a supported single-rank IU4 head"}, std::cerr);
            std::fprintf(stderr,
                         "STRIX_QWEN_SCREEN_HEAD_ROT declined: requires TURBO, gfx1151 wave32, single-rank IU4 %ux%u "
                         "(got profile=%s arch=%s warp=%d fmt=%u %ux%u bytes=%zu)\n",
                         qwen35::Qwen35RotHead::vocab, qwen35::Qwen35RotHead::width,
                         strix::profile::name(opt.profile),
                         graph_arch.c_str(), graph_props.warpSize, unsigned(head.fmt), V, H, head.bytes);
        } else {
            namespace rot = core::screen_head_rot;
            auto rs = std::make_unique<RotScreen>();
            rs->sigma = qwen35::Qwen35RotHead::configured_sigma();
            rs->head.w = head.data;
            alloc0(&rs->index, sizeof(*rs->index));
            alloc0(&rs->workspace, sizeof(*rs->workspace));
            alloc0(&rs->part_val, qwen35::Qwen35RotHead::max_rows * rot::partials * sizeof(float));
            alloc0(&rs->part_id, qwen35::Qwen35RotHead::max_rows * rot::partials * sizeof(unsigned));
            alloc0(&rs->bad, sizeof(unsigned));
            HK(rot::build(rs->index, rs->head, stream));
            rot_screen = std::move(rs);
            if (!opt.quiet)
                std::printf("screened-head: rotated-sign-v1 IU4 opt-in statistical %.2f sigma, "
                            "%u rows x %u, %u-bit prefix (%.1f MiB scan), fallback > %u rows\n",
                            double(rot_screen->sigma), V, H, qwen35::Qwen35RotHead::prefix,
                            double(qwen35::Qwen35RotHead::prefix_scan_bytes) / double(1U << 20),
                            rot::limit);
        }
    }
    if (screen_requested && head.fmt != 8U && !rot_screen) {
        strix::profile::record_decline({"STRIX_QWEN_SCREENED_LM_HEAD", "screened", "full",
            strix::profile::DeclineOrigin::load, "fmt=" + std::to_string(unsigned(head.fmt)),
            "only Q8_0 supported"}, std::cerr);
        std::fprintf(stderr, "STRIX_QWEN_SCREENED_LM_HEAD declined: %s (fmt=%u) requires full head, only Q8_0 supported\n",
                     head.fmt == kIu4Fmt ? "IU4" : "non-Q8_0", unsigned(head.fmt));
    }
    if (screen_requested && head.fmt == 8U && !tp.slots) {
        const unsigned lanes = std::min(std::max(kMaxRows, opt.packed_rows), core::screened_head_plan::kMaxLanes);
        screen.emplace(head.data, head.row_bytes, V, H, 0.0F, stream, core::screened_head_plan::kQ8PlaneBits, lanes);
        if (screen->usable()) {
            screen_reply.init(lanes);
            if (!opt.quiet)
                std::printf("screened-head: Q8_0 %u-bit plane, %u rows x %u, %u lanes, %.1f KiB plane+norms\n",
                            screen->plane_bits(), V, H, screen->max_lanes(), double(screen->device_bytes()) / 1024.0);
        } else {
            screen.reset();
        }
    }
}

std::string HipEngine::Impl::load_loop_adapter(const core::LoopPlan& plan, const core::LoopAdapterPack& pack, const core::ThinkingRows& think) {
    if (lp.on) throw std::logic_error("load_loop_adapter: already loaded");
    core::require_loop_start(!slots.empty(), committed, pending);
    if (tp.slots || mtp.ok) throw std::logic_error("load_loop_adapter: bind before load_mtp / enable_tp");
    if (own_begin != 0U || own_end != cfg.layers) throw std::logic_error("load_loop_adapter: needs the whole model on this rank");
    if (opt.decode_kv != DecodeKv::exact && opt.decode_kv != DecodeKv::split &&
        opt.decode_kv != DecodeKv::kv8 && opt.decode_kv != DecodeKv::kv4)
        throw std::invalid_argument("looped depth: unsupported KV shadow");
    if (!plan.valid() || !plan.looped() || plan.layers != cfg.layers || plan.first == 0U)
        throw std::invalid_argument("looped depth: the plan must loop a range after layer 0 of this trunk");
    core::require_fixed_loop_exit(plan);
    think.validate(V);
    if (plan.kv != core::LoopKv::per_pass || plan.state != core::LoopState::per_pass)
        throw std::invalid_argument("looped depth: this engine executes per-pass KV / state and a fixed exit");
    if (pack.hidden != H || pack.passes != plan.passes || pack.entry.size() + 1U != plan.passes)
        throw std::invalid_argument("looped depth: the adapter pack was folded for another depth or width");
    const unsigned T = plan.passes, RS = std::max(kMaxRows, opt.prefill_rows);
    using core::loop_bytes::mul;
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
    const auto matrix = [](const core::AdapterMatrix& m, unsigned inputs, unsigned outputs) {
        return inputs && outputs && inputs % 16U == 0U && m.cols == inputs && m.rows == outputs &&
               m.w.size() == core::loop_bytes::mul(inputs, outputs);
    };
    const unsigned entry_rank = pack.entry_b.cols;
    if (pack.norm_a.size() != H || pack.norm_s.size() != H || !matrix(pack.entry_a_state, H, entry_rank) ||
        !matrix(pack.entry_a_anchor, H, entry_rank) || !matrix(pack.entry_b, entry_rank, H))
        throw std::invalid_argument("loop adapter: invalid entry projection or norm");
    for (const auto& e : pack.entry)
        if (e.gate_state.size() != H || e.gate_mix.size() != H)
            throw std::invalid_argument("loop adapter: invalid entry gate width");
    std::vector<bool> seen(cfg.layers);
    unsigned rank_max = entry_rank;
    for (const auto& lpk : pack.layers) {
        if (lpk.layer >= cfg.layers || seen[lpk.layer] || lpk.layer < plan.first || lpk.core != plan.is_core(lpk.layer))
            throw std::invalid_argument("loop adapter: invalid or duplicate layer " + std::to_string(lpk.layer));
        seen[lpk.layer] = true;
        const bool gdn = gdn_index[lpk.layer] != ~0U;
        using S = core::AdapterSite;
        std::array<bool, static_cast<unsigned>(S::count)> sites{};
        for (const auto& lo : lpk.lora) {
            const auto index = static_cast<unsigned>(lo.site);
            if (index >= sites.size() || sites[index])
                throw std::invalid_argument("loop adapter: invalid or duplicate projection site");
            sites[index] = true;
            const auto [in, out] = widths(lo.site);
            const bool gdn_site = lo.site == S::gdn_qkv || lo.site == S::gdn_a || lo.site == S::gdn_b || lo.site == S::gdn_out;
            const bool attn_site = lo.site == S::attn_q || lo.site == S::attn_k || lo.site == S::attn_v || lo.site == S::attn_o;
            if ((gdn_site && !gdn) || (attn_site && gdn) || !matrix(lo.a, in, lo.a.rows) ||
                lo.b.size() != (lpk.core ? T - 1U : 1U) ||
                !std::all_of(lo.b.begin(), lo.b.end(), [&](const auto& b) { return matrix(b, lo.a.rows, out); }))
                throw std::invalid_argument("loop adapter: layer " + std::to_string(lpk.layer) + " site " +
                                            std::string(core::adapter_site_name(lo.site)) + " does not fit this trunk");
            rank_max = std::max(rank_max, lo.a.rows);
        }
        if (lpk.core) {
            const auto rank = lpk.mix_a.rows;
            if (lpk.mixer.size() != T - 1U || lpk.mixer_norm.size() != H ||
                !matrix(lpk.mix_a, H, rank) || !matrix(lpk.mix_b, rank, H))
                throw std::invalid_argument("loop adapter: invalid core mixer");
            for (const auto& m : lpk.mixer)
                if (m.gamma.size() != H || m.kappa.size() != H)
                    throw std::invalid_argument("loop adapter: invalid mixer gate width");
            rank_max = std::max(rank_max, rank);
        }
    }
    for (unsigned l = plan.first; l < plan.end; ++l)
        if (!seen[l]) throw std::invalid_argument("loop adapter: core layer " + std::to_string(l) + " has no mixer");

    // Stage all uploads and state locally. A failed allocation or copy leaves the engine retryable.
    LoopData next;
    namespace cs = strix::attn::cache_shadow;
    const auto form = attn_core::split_decode::shadow_form(decode_read(opt.decode_kv));
    const auto shadow_row = decode_kv_shadow(opt.decode_kv) ? cs::shadow_bytes(form, 1U, KW) : 0U;
    next.bytes = core::loop_bytes::measure(plan, layer_bytes, core::loop_bytes::add(onorm.bytes, head.bytes),
                                         opt.max_positions, mul(KW, sizeof(std::uint16_t)), sb, cb, shadow_row);
    next.plan = plan;
    next.omega = pack.omega;
    next.think = think;
    // The anchor is projected once. State, shared mixers and core LoRA A are read on every later pass.
    // Each folded gate pair and LoRA B is specific to one pass.
    next.norm_a = next.loop_gain(pack.norm_a);
    next.norm_s = next.loop_gain(pack.norm_s, T - 1U);
    next.entry_as = next.loop_rows(pack.entry_a_state, T - 1U);
    next.entry_aa = next.loop_rows(pack.entry_a_anchor);
    next.entry_b = next.loop_rows(pack.entry_b, T - 1U);
    for (const auto& e : pack.entry) {
        next.gate_state.push_back(next.loop_f32(e.gate_state));
        next.gate_mix.push_back(next.loop_f32(e.gate_mix));
    }
    next.layers.resize(cfg.layers);
    for (const auto& lpk : pack.layers) {
        auto& dst = next.layers[lpk.layer];
        // The A rows of the sites that read the input norm are uploaded once, stacked: the same bytes and the same
        // resident / visited accounting as one upload per site (every member is read on the same visits). Off keeps
        // one allocation per site.
        if (loop_lora_group()) dst.group = core::plan_lora_input_group(lpk, gdn_index[lpk.layer] != ~0U);
        if (dst.group.grouped() && loop_lora_group(RS))
            rank_max = std::max(rank_max, dst.group.rows);
        if (dst.group.grouped())
            dst.a_in = next.loop_rows(core::stack_lora_input_a(lpk, dst.group), lpk.core ? T - 1U : 1U);
        for (const auto& lo : lpk.lora) {
            LoopLora l;
            l.site = lo.site;
            if (const auto* member = dst.group.find(lo.site)) {
                l.a = dst.a_in;  // a view of the member's rows
                l.a.data = dst.a_in.data + std::size_t{member->first} * dst.a_in.row_bytes;
                l.a.outputs = member->rank;
                l.a.bytes = std::size_t{member->rank} * dst.a_in.row_bytes;
            } else {
                l.a = next.loop_rows(lo.a, lpk.core ? T - 1U : 1U);
            }
            for (const auto& b : lo.b) l.b.push_back(next.loop_rows(b));
            dst.lora.push_back(std::move(l));
        }
        if (lpk.core) {
            dst.norm = next.loop_gain(lpk.mixer_norm, T - 1U);
            dst.mix_a = next.loop_rows(lpk.mix_a, T - 1U);
            dst.mix_b = next.loop_rows(lpk.mix_b, T - 1U);
            for (const auto& m : lpk.mixer) {
                dst.gamma.push_back(next.loop_f32(m.gamma));
                dst.kappa.push_back(next.loop_f32(m.kappa));
            }
        }
    }
    // Per-pass layers: the trunk's weights, their own KV (max_positions rows) and GDN matrix / conv state.
    auto indices = gdn_index;
    indices.reserve(plan.visits());
    unsigned recurrent = n_gdn;
    next.pass_layers.reserve(plan.visits() - cfg.layers);
    for (unsigned v = plan.end; v < plan.core_end_visit(); ++v) {
        const auto visit = plan.visit(v);
        const auto l = visit.physical_layer;
        if (plan.trunk_first_slot(visit) != indices.size()) throw std::logic_error("non-contiguous loop state");
        Layer y = L[l];
        y.v_t = nullptr;
        y.k8 = y.v8 = nullptr;
        y.k8_scale = y.v8_scale = nullptr;
        if (gdn_index[l] != ~0U) {
            indices.push_back(recurrent++);
        } else {
            indices.push_back(~0U);
            y.k_cache = next.loop_alloc<std::uint16_t>(next.bytes.kv_plane);
            y.v_cache = next.loop_alloc<std::uint16_t>(next.bytes.kv_plane);
            if (shadow_row) {
                const auto codes = mul(opt.max_positions, cs::code_bytes(form, KW));
                const auto scales = mul(opt.max_positions, mul(KW / cs::group, sizeof(std::uint16_t)));
                y.k8 = next.loop_alloc<std::int8_t>(codes);
                y.v8 = next.loop_alloc<std::int8_t>(codes);
                y.k8_scale = next.loop_alloc<std::uint16_t>(scales);
                y.v8_scale = next.loop_alloc<std::uint16_t>(scales);
            }
        }
        next.pass_layers.push_back(y);
    }
    const auto rows = [&](std::size_t width) { return next.loop_alloc<float>(mul(mul(width, RS), sizeof(float))); };
    next.anchor = rows(H);
    next.m_prev = rows(H);
    next.ns = rows(H);
    next.na = rows(H);
    next.delta = rows(H);
    next.ta = rows(rank_max);
    next.t = rows(rank_max);
    next.t_floats = mul(rank_max, RS);
    // Adapter and ordinary FFNs are mutually exclusive within a visit on the same stream.
    next.g = wide.g ? wide.g : rows(I);
    next.u = wide.u ? wide.u : rows(I);
    if (RS > core::ThinkingRows::mask_rows) {
        next.think_dev = next.loop_alloc<std::uint8_t>(RS);
        void* host = nullptr;
        HK(hipHostMalloc(&host, RS, hipHostMallocDefault));
        next.think_host.reset(static_cast<std::uint8_t*>(host));
    }
    char line[512];
    const auto mib = [](std::size_t bytes) { return double(bytes) / double(1U << 20); };
    std::snprintf(line, sizeof line,
                  "loop: %u passes over layers %u..%u (pass 0 stock, committed state %.1f MiB per additional pass, %.1f MiB extra), "
                  "KV %.1f MiB at %u positions, committed GDN %.1f MiB, adapter %.1f MiB, "
                  "GDN matrix R+W %.1f MiB and visited weights %.1f MiB per walk, extrapolation omega %.2f on %s",
                  T, plan.first, plan.end - 1U, mib(next.bytes.extra_per_pass), mib(next.bytes.extra_state),
                  mib(next.bytes.kv_capacity), opt.max_positions, mib(next.bytes.recurrent), mib(next.bytes.adapter_resident),
                  mib(next.bytes.matrix_rw), mib(next.bytes.visited_weights), double(next.omega),
                  next.omega == 0.0F ? "no rows" : think.enabled() ? "thinking rows" : "no rows (no think token ids)");
    std::string receipt(line);
    // Start every pass from the same zero state: a prior import_state(..., pass 0, ...) on a fresh engine leaves
    // committed == 0 but pass 0 seeded, which would pair it with zero passes 1..T-1.
    reset_state(next);
    if (recurrent != n_gdn) allocate_recurrent(recurrent);
    gdn_index = std::move(indices);
    ffn_graphs.reset();  // transition from physical-layer stages to visit stages
    next.on = true;
    lp = std::move(next);
    point_gdn_layers();
    return receipt;
}

void HipEngine::Impl::enable_tp(unsigned rank, const std::vector<double>& rates, HipEngine::TpGather gather, bool full_logits) {
    namespace ptp = strix::pair::tp;
    const unsigned R = unsigned(rates.size());
    if (tp.slots) throw std::logic_error("enable_tp: already configured");
    if (lp.on && opt.decode_kv != DecodeKv::exact)
        throw std::invalid_argument("looped TP requires exact attention");
    if (lp.on && R != 2U) throw std::invalid_argument("enable_tp: looped depth requires a tensor pair");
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
    auto qkv_s = ptp::gdn_qkv_channels(KH, kd, vd, keys[rank], vh);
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
    static const bool int8_wire_on = strix::pair::int8_g256_wire::int8_wire_enabled(false);
    tp.f16 = f16_on;
    tp.int8_wire = (R == 2U) && int8_wire_on;
    tp.split_draft = split_draft_on && mtp.ok && !lp.on;  // the looped leader proposes, both ranks verify
    if (tp.split_draft && mtp.blk.q.fmt != kIu4Fmt && !mtp.blk.q.row_bytes) throw std::runtime_error("enable_tp: MTP weights not splittable");
    if (tp.head_split)  // the rank's local logits (trunk head share) live in its slot; a replicated head uses `logits`
        for (const auto& c : hc.cols) maxw = std::max(maxw, c.count);
    if (tp.split_draft)  // the draft subset share (64-column blocks of at most V columns): +-1 unit each
        for (const auto& u : ptp::split_units(V / 64U, rates)) maxw = std::max(maxw, u.size() * 64U + 128U);
    tp.slot_floats = kMaxRows * maxw;
    alloc0(&tp.slots, std::size_t(R) * tp.slot_floats * 4U);
    alloc0(&tp.picks, std::size_t(R) * tp.pick_floats * 4U);
    if (tp.f16) alloc0(&tp.hslots, std::size_t(R) * tp.slot_floats * 2U);
    if (tp.int8_wire) alloc0(&tp.wslots, std::size_t(R) * strix::pair::int8_g256_wire::wire_bytes(tp.slot_floats));
    if (tp.split_draft) alloc0(&tp.didx, kMaxRows * 4U);
    tp.rates = rates;
    if (n_gdn) tp.core = tp_make_join(core_s, GV);
    tp.ctx = tp_make_join(ctx_s, QW);
    tp.hid = tp_make_join(hid_s, H);
    tp.mlp = tp_make_join(mlp_s, I);
    if (tp.head_split) {  // keep the join map available across changes of score demand
        std::vector<std::vector<ptp::Segment>> head_s;
        for (const auto& c : hc.cols) head_s.push_back({c});
        tp.head = tp_make_join(head_s, V);
    }
    tp_upload(&tp.sel_vh, ptp::select_map(vh));
    alloc0(&tp.bfull, std::size_t(kMaxRows) * GH * 4U);
    alloc0(&tp.afull, std::size_t(kMaxRows) * GH * 4U);
    const std::size_t ck = cfg.gdn_conv_kernel;
    for (unsigned l = 0; l < cfg.layers; ++l) {
        auto& y = L[l];
        if (gdn_index[l] != ~0U) {
            y.tqkv = tp_repack(y.qkv, qkv_s);
            y.tz = tp_repack(y.z, z_s);
            alloc0(&y.tconv, std::size_t(tp.gc) * ck * 4U);
            tp_rows(y.tconv, y.conv.data, qkv_s, ck * 4U);
            alloc0(&y.tdt, std::size_t(tp.gh) * 4U);
            tp_rows(y.tdt, y.dt.data, vh, 4U);
            alloc0(&y.ta, std::size_t(tp.gh) * 4U);
            tp_rows(y.ta, y.a.data, vh, 4U);
        }
    }
    if (lp.on) {
        // Pass copies own only state. Share the physical layer's repacked weights.
        for (unsigned v = lp.plan.end; v < lp.plan.core_end_visit(); ++v) {
            const auto visit = lp.plan.visit(v);
            auto& dst = state_layer(lp.plan.trunk_first_slot(visit));
            const auto& src = L[visit.physical_layer];
            dst.tqkv = src.tqkv; dst.tz = src.tz;
            dst.tconv = src.tconv; dst.tdt = src.tdt; dst.ta = src.ta;
        }
        const ptp::AdapterColumns columns{qkv_s, {2U * D * tp.hq0, 2U * D * tp.nq},
                                          {D * tp.kv0, D * tp.nkv}, {tp.oc0, tp.ocn}, {tp.gu0, tp.gun}, GH};
        for (auto& layer : lp.layers) for (auto& lo : layer.lora) {
            const auto parts = columns.rows(lo.site);
            for (const auto& b : lo.b) {
                if (parts.size() == 1U) {
                    lo.tp_b.push_back(tp_sub(b, parts[0].global, parts[0].count));
                } else {
                    // Segmented Q | K | V follows exactly the same head map as the trunk.
                    Tensor local = b;
                    local.outputs = ptp::width(parts);
                    local.bytes = local.outputs * b.row_bytes;
                    local.data = lp.loop_alloc<std::uint8_t>(local.bytes);
                    tp_rows(local.data, b.data, parts, b.row_bytes);
                    lo.tp_b.push_back(local);
                }
            }
        }
    }
    tp.qkv_channels = std::move(qkv_s);
    tp.value_heads = vh;
    slice_tp_state();
    if (rot_screen) {
        HK(hipStreamSynchronize(stream));
        rot_screen.reset();
    }
    tp.on = true;
    char buf[768];
    std::snprintf(buf, sizeof buf,
                  "tp rank %u/%u: gdn key heads [%u,+%u) value heads %u, kv heads [%u,+%u) q heads %u, hidden cols [%u,+%u), "
                  "mlp cols [%u,+%u), head %s [%u,+%u)%s; gathers/token %u (4/layer + %u), slot %u floats; core/ctx/gu gathers %s; "
                  "mtp drafter %s",
                  rank, R, tp.kb, tp.nk, tp.gh, tp.kv0, tp.nkv, tp.nq, tp.oc0, tp.ocn, tp.gu0, tp.gun,
                  tp.head_split ? "split" : "replicated", tp.hd0, tp.hdn, tp.full_logits ? " full logits" : "",
                  4U * (lp.on ? lp.plan.visits() : cfg.layers) + (tp.head_split ? 1U : 0U), tp.head_split ? 1U : 0U,
                  tp.slot_floats,
                  tp.int8_wire ? (tp.f16 ? "int8_g256 (fp16 dst)" : "int8_g256")
                               : !tp.f16 ? "fp32" : lp.on ? "fp16 (fp32 for adapter inputs)" : "fp16",
                  !mtp.ok ? "none" : lp.on ? "leader" : tp.split_draft ? "split (6 gathers/call)" : "replicated");
    tp.receipt = buf;
}

void HipEngine::Impl::slice_tp_state() {
    const std::size_t pitch = std::size_t{KW} * sizeof(std::uint16_t);
    const std::size_t column = std::size_t{tp.kv0} * D * sizeof(std::uint16_t);
    const std::size_t width = std::size_t{tp.nkv} * D * sizeof(std::uint16_t);
    const auto cache_rows = tp.split_draft ? opt.max_positions : committed;
    core::HipRowCompaction compact(std::max({sb, cb, cache_rows * pitch, std::size_t{4}}), stream);
    if (tp.split_draft)
        for (auto* cache : {mtp.blk.k_cache, mtp.blk.v_cache})
            compact.columns(cache, opt.max_positions, pitch, column, width);

    for (unsigned l = 0; l < gdn_index.size(); ++l) {
        auto& y = state_layer(l);
        if (gdn_index[l] != ~0U) {
            tp_rows(y.gdn_state, compact.stage(y.gdn_state, sb), tp.value_heads, sb / GH);
            tp_rows(y.conv_state, compact.stage(y.conv_state, cb), tp.qkv_channels,
                    std::size_t{cfg.gdn_conv_kernel} * sizeof(std::uint16_t));
        } else if (committed) {
            for (auto* cache : {y.k_cache, y.v_cache})
                compact.columns(cache, committed, pitch, column, width);
        }
    }
    compact.finish();
    vt_valid = kv8_valid = 0;
}

void HipEngine::Impl::load_mtp(const std::string& path, const core::LoopSpec* spec) {
    if (mtp.ok) throw std::logic_error("load_mtp: already loaded");
    if (!slots.empty()) throw std::logic_error("load_mtp: load the MTP layer before configure_slots (slot caches)");
    if (lp.on != (spec != nullptr)) throw std::logic_error("load_mtp: a looped adapter requires load_loop_mtp");
    if (spec) {
        const auto plan = spec->plan(lp.plan.passes);
        if (plan.layers != lp.plan.layers || plan.first != lp.plan.first || plan.end != lp.plan.end ||
            plan.kv != lp.plan.kv || plan.state != lp.plan.state)
            throw std::invalid_argument("load_loop_mtp: calibration does not describe the active loop");
        spec->require_drafter(lp.plan.passes, std::filesystem::path(path).filename().string());
        core::require_loop_start(false, committed, pending);
    }
    if (tp.slots) throw std::logic_error("load_mtp: load the MTP layer before enable_tp (its cache is sliced there)");
    if (own_begin != 0U || own_end != cfg.layers) throw std::logic_error("load_mtp: needs the whole model on this rank");
    const auto roles = dense_mtp_weights(H, I, QW, KW, D);
    const auto targets = mtp.weights();
    static_assert(roles.size() == targets.size());
    if (spec && std::filesystem::path(path).extension() == ".safetensors") {
        const auto archive = weights::load_safetensors(path);
        validate_dense_mtp(roles, archive);
        core::HipRangeWeightLoader file(path);
        for (std::size_t i = 0; i < roles.size(); ++i) {
            const auto& role = roles[i];
            const auto& tensor = archive.at(role.checkpoint);
            auto& dst = *targets[i];
            dst.inputs = role.inputs;
            dst.outputs = role.outputs ? role.outputs : 1U;
            dst.fmt = role.outputs ? 30U : 0U;
            dst.row_bytes = std::size_t{role.inputs} * (role.outputs ? 2U : 4U);
            dst.bytes = dst.row_bytes * dst.outputs;
            HK(hipMalloc(&dst.data, dst.bytes));
            if (role.outputs) {
                file.load(tensor.offset, dst.bytes, dst.data);
            } else {
                const auto gain = dense_mtp_gain(tensor);
                HK(hipMemcpy(dst.data, gain.data(), dst.bytes, hipMemcpyHostToDevice));
            }
        }
        file.ready();
    } else {
        Loader loader(path);
        const std::string b = "blk." + std::to_string(cfg.layers) + ".";
        for (std::size_t i = 0; i < roles.size(); ++i) {
            const auto& role = roles[i];
            auto& dst = *targets[i];
            dst = loader.load(b + role.gguf);
            if (dst.inputs != role.inputs || dst.outputs != (role.outputs ? role.outputs : 1U) ||
                (!role.outputs && dst.fmt != 0U) ||
                (role.outputs && dst.fmt != 30U && dst.fmt != 8U && dst.fmt != kIu4Fmt))
                throw std::runtime_error("MTP tensor incompatible with trunk: " + b + role.gguf);
        }
        loader.ready(opt.quiet);
    }
    auto& y = mtp.blk;
    mtp_bytes = 0;
    for (const auto* t : targets) mtp_bytes += t->bytes;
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
    if (!opt.quiet) std::printf("mtp loaded %.2f GiB (blk.%u)\n", double(mtp_bytes) / double(1ULL << 30), cfg.layers);
}

HipEngine::HipEngine() : p_(std::make_unique<Impl>()) {}
HipEngine::~HipEngine() = default;

std::unique_ptr<HipEngine> HipEngine::from_gguf(const std::string& path, const HipEngineOptions& opt) {
    if (!supports_packed_rows(opt.packed_rows) || (opt.packed_rows > kMaxRows && !opt.wide_exact))
        throw std::invalid_argument("packed rows must be 16, 32 or 64 (wide packed rows require exact projections)");
    std::unique_ptr<HipEngine> e(new HipEngine());
    e->p_->opt = opt;
    e->p_->load(path);
    return e;
}
const Config& HipEngine::config() const { return p_->cfg; }
std::uint32_t HipEngine::vocab() const { return p_->V; }
std::uint32_t HipEngine::prefill_rows() const { return std::max(kMaxRows, p_->opt.prefill_rows); }
std::uint32_t HipEngine::committed() const { return p_->committed; }
std::uint64_t HipEngine::weight_bytes() const { return p_->lp.on ? p_->lp.bytes.visited_weights : p_->pass_weight_bytes; }
std::uint64_t HipEngine::head_weight_bytes() const { return p_->head.bytes; }
std::uint64_t HipEngine::mtp_weight_bytes() const { return p_->mtp_bytes; }
std::uint64_t HipEngine::state_bytes_per_pass() const {
    return p_->lp.on ? p_->lp.bytes.matrix_rw : 2ULL * p_->sb * p_->n_gdn;
}
std::uint32_t HipEngine::kv_bytes_per_position() const {
    return p_->lp.on ? p_->lp.bytes.kv_per_position : std::uint32_t(p_->kv_pos_bytes);
}
void HipEngine::reset() {
    p_->reset_state();
    p_->decode_failed = false;
}
std::string HipEngine::load_loop_adapter(const core::LoopPlan& plan, const core::LoopAdapterPack& pack,
                                         const core::ThinkingRows& thinking) {
    return p_->load_loop_adapter(plan, pack, thinking);
}
bool HipEngine::looped() const { return p_->lp.on; }
pair::PairHello HipEngine::pair_hello(std::uint32_t protocol, std::uint32_t rank) const {
    return pair::native_hello(protocol, rank);
}
std::size_t HipEngine::packed_slot_state_bytes(std::uint32_t rows) const { return p_->packed_slot_state_bytes(rows); }
void HipEngine::export_packed_slot(std::uint32_t lane, std::uint32_t rows, std::span<std::byte> state) const {
    auto& p = *p_;
    if (state.size() != p.packed_slot_state_bytes(rows) || p.book.committed(lane) != rows ||
        std::ranges::any_of(p.book.pending(), [lane](const auto& group) { return group.slot == lane; }))
        throw std::invalid_argument("packed Qwen capture requires the committed frontier");
    auto* output = state.data();
    p.packed_slot_image(p.slots.at(lane), rows, [&](const void* device, std::size_t bytes) {
        HK(hipMemcpyAsync(output, device, bytes, hipMemcpyDeviceToHost, p.stream));
        output += bytes;
    });
    HK(hipStreamSynchronize(p.stream));
}
void HipEngine::import_packed_slot(std::uint32_t lane, std::uint32_t rows, std::span<const std::byte> state) {
    auto& p = *p_;
    if (state.size() != p.packed_slot_state_bytes(rows) || !p.book.pending().empty())
        throw std::invalid_argument("invalid packed Qwen restore");
    p.reset_slot(lane);
    auto& slot = p.slots.at(lane);
    p.extend_slot(slot, rows);
    auto* input = state.data();
    p.packed_slot_image(slot, rows, [&](void* device, std::size_t bytes) {
        HK(hipMemcpyAsync(device, input, bytes, hipMemcpyHostToDevice, p.stream));
        input += bytes;
    });
    HK(hipStreamSynchronize(p.stream));
    p.book.set_committed(lane, rows);
}

void HipEngine::configure_slots(std::uint32_t slots) { p_->configure_slots(slots); }
void HipEngine::reset_slot(std::uint32_t slot) { p_->reset_slot(slot); }
void HipEngine::release_slot(std::uint32_t slot) { p_->release_slot(slot); }
void HipEngine::bind_slot_image(std::uint32_t slot, const vision::ImagePromptPlan& plan,
                                const std::array<std::uint8_t, 32>& rotary_axis) {
    p_->bind_slot_image(slot, plan, rotary_axis);
}
void HipEngine::clear_slot_image(std::uint32_t slot) { p_->clear_slot_image(slot); }
void HipEngine::forward_slots(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> tokens,
                              std::uint32_t eager, std::span<std::uint32_t> top) {
    p_->forward_slots(groups, tokens, eager, top);
}
void HipEngine::commit_slots(std::span<const std::uint32_t> keep) { p_->commit_slots(keep); }
const float* HipEngine::slot_logits_at(std::uint32_t row) const {
    if (row < p_->score_first || row >= p_->score_rows || !p_->slot_out.logits)
        throw std::invalid_argument("invalid packed Qwen score row");
    std::size_t score = row - p_->score_first;
    if (p_->score_prompt_count != 0U) {
        const auto ends = std::span(p_->score_prompt_ends).first(p_->score_prompt_count);
        const auto it = std::ranges::find(ends, row);
        if (it == ends.end()) throw std::invalid_argument("invalid grouped Qwen prompt score row");
        score = static_cast<std::size_t>(it - ends.begin());
    }
    const float* ptr = p_->slot_out.logits + score * p_->V;
    p_->materialize_logits(ptr);
    return ptr;
}
void HipEngine::read_slot_logits(std::uint32_t row, std::span<float> logits) const {
    if (logits.size() != p_->V) throw std::invalid_argument("invalid packed Qwen vocabulary width");
    auto out = p_->slot_out;
    out.logits = slot_logits_at(row);
    read_logits(out, 1, logits.data());
}
bool HipEngine::sample_logits_rows(const HipRowsOut& out, TokenSampler& sampler, std::uint64_t first,
                                  std::span<std::uint32_t> ids) {
    if (!device_token_sampling_enabled(sampler.policy())) return false;
    if (!out.logits || ids.empty() || ids.size() > HipEngine::max_rows())
        throw std::invalid_argument("invalid Qwen sample rows");
    p_->materialize_logits(out.logits);
    std::array<DeviceSampleRow, HipEngine::max_rows()> rows{};
    for (std::size_t row = 0; row < ids.size(); ++row)
        rows[row] = {{{}, reinterpret_cast<std::uintptr_t>(out.logits + row * p_->V),
                      std::uint64_t{p_->V} * sizeof(float), 0U}, first + row};
    const auto decided = p_->token_sampler.device(p_->V, HipEngine::max_rows()).decide(
        sampler, std::span(rows).first(ids.size()), p_->stream);
    for (std::size_t row = 0; row < ids.size(); ++row) ids[row] = decided[row].token;
    return true;
}
bool HipEngine::sample_slot_window(std::uint32_t row, TokenSampler& sampler, std::uint64_t first,
                                  std::span<std::uint32_t> ids) {
    if (p_->score_prompt_count != 0U || row >= p_->score_rows || ids.size() > p_->score_rows - row)
        throw std::invalid_argument("invalid packed Qwen sampled window");
    auto out = p_->slot_out;
    out.logits = slot_logits_at(row);
    return sample_logits_rows(out, sampler, first, ids);
}
void HipEngine::sample_slot_windows(std::span<serve::CohortSampleWindow> windows) {
    if (p_->score_prompt_count != 0U) return;
    p_->token_sampler.sample(windows, p_->score_rows, [&](std::uint32_t row) {
        return slot_logits_at(row);
    }, p_->V, p_->V, HipEngine::max_rows(), false, p_->stream, "invalid packed Qwen sample window");
}
std::uint32_t HipEngine::sample_slot_row(std::uint32_t row, TokenSampler& sampler, std::uint64_t position) {
    auto out = p_->slot_out;
    out.logits = slot_logits_at(row);
    std::uint32_t id{};
    if (sample_logits_rows(out, sampler, position, std::span(&id, 1))) {
        sampler.count(TokenDecision{id});
        return id;
    }
    std::vector<float> logits(p_->V);
    read_logits(out, 1U, logits.data());
    return sampler.decide(logits, position, nullptr).token;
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
bool HipEngine::supports_pipelined_decode() const noexcept {
    return !p_->tp.on && !p_->lp.on && !p_->mtp.ok && !p_->pending && !p_->decode_failed &&
        p_->stage_begin == 0U && p_->stage_end == p_->cfg.layers;
}
std::vector<std::uint32_t> HipEngine::decode_pipelined(std::uint32_t seed, std::uint32_t budget) {
    if (!supports_pipelined_decode())
        throw std::logic_error("Qwen pipelined decode requires a committed, one-rank full-model prefix");
    struct Queue final : ResidentDecodeQueue {
        explicit Queue(Impl& engine) : engine_(engine), readback_(engine.stream) {}
        std::uint32_t window_size() const noexcept override { return core::HipDecodeReadback::width; }
        void begin(const SerialTokenContinuationRequest& request) override {
            input_ = readback_.seed(request.initial_token);
        }
        void enqueue(std::uint32_t slot, std::uint32_t steps) override {
            readback_.clear(slot);
            for (std::uint32_t step = 0; step < steps; ++step) {
                const Impl::ResidentDecodeRow row{input_, readback_.id(slot, step), readback_.status(slot)};
                engine_.run_range(0U, engine_.cfg.layers, nullptr, 1U, LogitRows::last, false, {}, 0U, &row);
                input_ = row.output;
            }
            readback_.enqueue(slot, steps);
        }
        std::span<const std::uint32_t> wait(std::uint32_t slot) override { return readback_.wait(slot); }
        void abort() noexcept override {
            readback_.drain();
            engine_.decode_failed = true;
        }
        Impl& engine_;
        core::HipDecodeReadback readback_;
        const std::uint32_t* input_{};
    } queue(*p_);
    return execute_resident_decode({seed, p_->committed, p_->cfg.vocab, p_->opt.max_positions,
                                    budget, 0U, false}, queue).generated_tokens;
}
HipRowsOut HipEngine::forward_prefill(const std::uint32_t* t, std::uint32_t rows, LogitRows want,
                                       std::span<const std::uint32_t> taps) {
    return p_->prefill(t, rows, want, taps);
}
std::uint64_t HipEngine::prefill_kv_only_windows() const { return p_->prefill_kv_windows; }
HipRowsOut HipEngine::forward_range(std::uint32_t first, std::uint32_t last, const std::uint32_t* t, std::uint32_t rows, LogitRows want) {
    return p_->run_range(first, last, t, rows, want, false);
}
std::uint32_t HipEngine::layer_begin() const { return p_->own_begin; }
std::uint32_t HipEngine::layer_end() const { return p_->own_end; }
float* HipEngine::hidden_rows() const { return p_->x; }
std::size_t HipEngine::hidden_row_bytes() const { return std::size_t(p_->H) * sizeof(float); }
void HipEngine::export_hidden(float* host, std::uint32_t rows) const {
    if (rows < 1U || rows > p_->scratch_rows()) throw std::invalid_argument("export_hidden: rows outside the window");
    HK(hipMemcpyAsync(host, p_->x, std::size_t(rows) * hidden_row_bytes(), hipMemcpyDeviceToHost, p_->stream));
    HK(hipStreamSynchronize(p_->stream));
}
void HipEngine::import_hidden(const float* host, std::uint32_t rows) const {
    if (rows < 1U || rows > p_->scratch_rows()) throw std::invalid_argument("import_hidden: rows outside the window");
    HK(hipMemcpyAsync(p_->x, host, std::size_t(rows) * hidden_row_bytes(), hipMemcpyHostToDevice, p_->stream));
}
void* HipEngine::stream_handle() const { return static_cast<void*>(p_->stream); }

void HipEngine::commit(std::uint32_t k) {
    auto& p = *p_;
    if (!p.pending) throw std::logic_error("commit without a pending window");
    if (k > p.pending) throw std::invalid_argument("commit(k): k > rows");
    p.commit_gdn_row_span(k);
    if (p.lp.on) p.lp.think.commit_mask(p.lp.pending_think_mask, k);
    p.committed += k;
    p.pending = 0;
}
void HipEngine::read_top(const HipRowsOut& o, std::uint32_t rows, std::uint32_t* host) const {
    HK(hipMemcpyAsync(host, o.top, rows * 4U, hipMemcpyDeviceToHost, p_->stream));
    HK(hipStreamSynchronize(p_->stream));
    p_->pick.check("read_top");
}
void HipEngine::read_logits(const HipRowsOut& o, std::uint32_t rows, float* host) const {
    p_->materialize_logits(o.logits);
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
    core::require_single_pass_state(p.lp.on, "state_bytes");
    if (p.tp.on) throw std::logic_error("state_bytes: tensor-parallel decode is on (the caches hold this rank's heads only)");
    if (first >= last || first < p.own_begin || last > p.own_end) throw std::invalid_argument("state_bytes: range outside the owned layers");
    std::size_t total = 0;
    for (auto l = first; l < last; ++l)
        total += p.gdn_index[l] != ~0U ? p.sb + p.cb : 2U * std::size_t(p.committed) * p.KW * 2U;
    return total;
}
void HipEngine::export_state(std::uint32_t first, std::uint32_t last, void* host) const {
    auto& p = *p_;
    core::require_single_pass_state(p.lp.on, "export_state");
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
    core::require_single_pass_state(p.lp.on, "import_state");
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
std::size_t HipEngine::state_row_bytes(std::uint32_t layer, std::uint32_t row_begin, std::uint32_t row_end) const {
    const auto& p = *p_;
    core::require_single_pass_state(p.lp.on, "state_row_bytes");
    if (p.tp.on) throw std::logic_error("state_row_bytes: tensor-parallel decode is on (the caches hold this rank's heads only)");
    if (layer < p.own_begin || layer >= p.own_end) throw std::invalid_argument("state_row_bytes: layer outside the owned range");
    if (row_begin >= row_end || row_end > p.opt.max_positions)
        throw std::invalid_argument("state_row_bytes: invalid row range");
    return p.gdn_index[layer] != ~0U ? p.sb + p.cb : 2U * std::size_t(row_end - row_begin) * p.KW * 2U;
}
void HipEngine::export_state_rows(std::uint32_t layer, std::uint32_t row_begin, std::uint32_t row_end, void* host) const {
    auto& p = *p_;
    core::require_single_pass_state(p.lp.on, "export_state_rows");
    if (p.tp.on) throw std::logic_error("export_state_rows: tensor-parallel decode is on (the caches hold this rank's heads only)");
    if (p.pending) throw std::logic_error("export_state_rows: a deferred window is pending");
    (void)state_row_bytes(layer, row_begin, row_end);
    auto* out = static_cast<std::byte*>(host);
    const auto copy = [&](const void* d, std::size_t bytes) {
        HK(hipMemcpyAsync(out, d, bytes, hipMemcpyDeviceToHost, p.stream)); out += bytes; };
    const auto& y = p.L[layer];
    if (p.gdn_index[layer] != ~0U) {
        copy(p.gdn_buf.committed_at(std::size_t(p.gdn_index[layer]) * p.sb / 4U), p.sb);
        copy(y.conv_state, p.cb);
    } else {
        const auto kv = std::size_t(row_end - row_begin) * p.KW * 2U;
        const auto off = std::size_t(row_begin) * p.KW;
        copy(y.k_cache + off, kv);
        copy(y.v_cache + off, kv);
    }
    HK(hipStreamSynchronize(p.stream));
}
void HipEngine::import_state_rows(std::uint32_t layer, std::uint32_t row_begin, std::uint32_t row_end, const void* host) {
    auto& p = *p_;
    core::require_single_pass_state(p.lp.on, "import_state_rows");
    if (p.tp.on) throw std::logic_error("import_state_rows: tensor-parallel decode is on (the caches hold this rank's heads only)");
    if (p.pending) throw std::logic_error("import_state_rows: a deferred window is pending");
    (void)state_row_bytes(layer, row_begin, row_end);
    const auto* in = static_cast<const std::byte*>(host);
    const auto copy = [&](void* d, std::size_t bytes) {
        HK(hipMemcpyAsync(d, in, bytes, hipMemcpyHostToDevice, p.stream)); in += bytes; };
    auto& y = p.L[layer];
    if (p.gdn_index[layer] != ~0U) {
        copy(p.gdn_buf.committed_at(std::size_t(p.gdn_index[layer]) * p.sb / 4U), p.sb);
        copy(y.conv_state, p.cb);
    } else {
        const auto kv = std::size_t(row_end - row_begin) * p.KW * 2U;
        const auto off = std::size_t(row_begin) * p.KW;
        copy(y.k_cache + off, kv);
        copy(y.v_cache + off, kv);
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
pair::tp::LoopTraffic HipEngine::loop_tp_traffic(bool full_logits) const {
    const auto& p = *p_;
    if (!p.lp.on) throw std::logic_error("loop_tp_traffic requires a loaded adapter");
    std::vector<pair::tp::LoopLayerTraffic> layers(p.cfg.layers);
    for (unsigned l = 0; l < p.cfg.layers; ++l) {
        const auto& y = p.L[l];
        auto& traffic = layers[l];
        if (p.gdn_index[l] != ~0U) {
            traffic.heads = p.cfg.gdn_key_heads;
            traffic.width = p.GV;
            traffic.trunk[0] = y.qkv.bytes + y.z.bytes + y.conv.bytes + y.dt.bytes + y.a.bytes + 2U * p.sb;
            traffic.trunk[1] = y.out.bytes;
        } else {
            traffic.heads = p.cfg.kv_heads;
            traffic.width = p.QW;
            traffic.trunk[0] = y.q.bytes + y.k.bytes + y.v.bytes +
                               std::size_t{p.committed} * p.KW * 2U * sizeof(std::uint16_t);
            traffic.trunk[1] = y.o.bytes;
        }
        traffic.trunk[2] = y.gate.bytes + y.up.bytes;
        traffic.trunk[3] = y.down.bytes;
        for (const auto& lo : p.lp.layers[l].lora) traffic.add_fold(lo.site, lo.b.front().bytes);
    }
    const auto bytes = weight_bytes() + state_bytes_per_pass() + std::uint64_t{p.committed} * kv_bytes_per_position();
    const unsigned split_vocab = p.head.fmt == kIu4Fmt && p.V % 64U == 0U ? p.V : 0U;
    return pair::tp::loop_traffic(p.lp.plan, layers, bytes, p.H, p.I, 64U,
                                   envcfg::flag("STRIX_TP_F16_GATHER", true), p.head.bytes, split_vocab, full_logits);
}
void HipEngine::enable_tp(std::uint32_t rank, const std::vector<double>& rates, TpGather gather, bool full_logits) {
    p_->enable_tp(rank, rates, gather, full_logits);
}
void HipEngine::set_tp_score_demand(bool read) {
    p_->tp.full_logits = read && p_->tp.head_split;
}
void HipEngine::recover_tp_scores(Rows& window, std::uint32_t count) {
    auto& p = *p_;
    if (!p.tp.on || !p.tp.head_split || !count || count > kMaxRows)
        throw std::logic_error("no split head window to recover");
    // A score hint may be conservative in either direction. Replay all columns locally
    // from the still-live trunk rows, without a collective the follower cannot expect.
    const auto* input = p.head_input(window, 0U, count);
    p.tp_cols(p.head, input, 0U, p.V, p.logits, p.V, count);
    p.deferred_trunk_head = {};
    window.logits = p.logits;
}
void HipEngine::begin_tp_prompt() {
    if (!p_->tp.slots || (p_->mtp.ok && !p_->lp.on) || p_->opt.decode_kv != DecodeKv::exact)
        throw std::logic_error("replicated TP prompt requires exact KV and target-only TP or a looped leader drafter");
    reset();
    p_->tp.on = false;
    p_->vt_valid = p_->kv8_valid = 0;
}
void HipEngine::begin_tp_decode() {
    if (!p_->tp.slots || p_->tp.on || p_->pending || !p_->committed)
        throw std::logic_error("TP decode requires a committed replicated prompt");
    p_->slice_tp_state();
    p_->tp.on = true;
}
bool HipEngine::tp_on() const { return p_->tp.on; }
std::optional<float> HipEngine::screen_head_rot_sigma() const {
    if (!p_->rot_screen) return std::nullopt;
    return p_->rot_screen->sigma;
}
std::string HipEngine::tp_receipt() const { return p_->tp.receipt; }
void HipEngine::sync() const { HK(hipStreamSynchronize(p_->stream)); }

void HipEngine::load_mtp(const std::string& path) { p_->load_mtp(path); }
void HipEngine::load_loop_mtp(const std::string& path, const core::LoopSpec& spec) { p_->load_mtp(path, &spec); }
bool HipEngine::supports_draft_rows() const {
    return p_->head.fmt == kIu4Fmt && p_->head.outputs == p_->V && p_->V % 64U == 0U;
}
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
