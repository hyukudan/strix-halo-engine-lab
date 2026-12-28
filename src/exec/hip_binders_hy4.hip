// Hy4-flash binders of the TOML spec path (hip_stage_binders.hpp): one per launcher row models/spec/hy4-flash.toml
// lowers to, each filling the launcher's arguments in the call form of the production decode step
// (src/hy4/hip/hy4_hip_forward.hip Impl::step / engram / site / attention / index_keys / index_group / index_select /
// ffn and the head of step, EXACT defaults: STRIX_DECODE_FUSE on, Q8 store epilogue on, separate attention
// projections, no FAST copies). The model views (flash policies, indexer views, norm traits, hc specs) are the
// forward's own (hy4_hip_views.inc), included here the same way.
//
// Buffers. Stage values live in the Program arena (port_address). Where the forward works in place (rope, norm of a
// prefix, inject, the rope-tail copy) and the arena gives the output its own buffer, the thunk first copies the input
// row into the output (same bits) and runs the launcher in place on the output. Caches, the query operand image, the
// indexer scratch, the A8 workspace and the greedy scratch are the engine's (Hy4BindState), as in the forward.
// `routes` holds the route's ids (u32 [top_k]) followed by its weights (f32 [top_k]).
// hip_runtime first: <cstring> must see the device memcpy overloads (std::memcpy in device code of the q8 rows).
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include <hip/hip_runtime.h>

#include "exec/hip_binders_hy4.hpp"

#include "attn_core/cache_rows.hpp"
#include "attn_core/dense_flash_prefill.hpp"
#include "attn_core/group_pool.hpp"
#include "attn_core/group_score_scan.hpp"
#include "attn_core/group_select_kernel.hpp"
#include "attn_core/sparse_flash_mla.hpp"
#include "core/hc_core.hpp"
#include "engram/hip/inject_kernel.hpp"
#include "engram/hip/row_kernel.hpp"
#include "hy4/hip/hy4_hip_plan.hpp"
#include "moe_core/route_wave_kernel.hpp"
#include "ops/glu/glu_device.hpp"
#include "ops/norm/norm_presets.hpp"
#include "ops/rope/rope_device.hpp"
#include "strix/ds41_moe.hpp"
#include "strix/hc/hc_contract.hpp"
#include "strix/hip_check.hpp"
#include "strix/hip_embedding_launcher.hpp"
#include "strix/core/hip_greedy_output.hpp"
#include "strix/hip_ggml_weight_formats.hpp"
#include "strix/hip_lm_head_launcher.hpp"
#include "strix/hip_moe_a8_down.hpp"
#include "strix/hip_moe_q4k_a8_probe.hpp"
#include "strix/hy4/presets.hpp"
#include "strix/moe_a8_down_contract.hpp"
#include "../hip_q8_rows_sites.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strix::hy4::hipbind {
namespace {
namespace hcs = strix::hc;
namespace mla = strix::attn_core::sparse::mla;
#include "hy4/hip/hy4_hip_views.inc"
}  // namespace
}  // namespace strix::hy4::hipbind

namespace strix::exec {
namespace {

namespace hb = strix::hy4::hipbind;
namespace hcs = strix::hc;
namespace hcc = strix::core::hc;
namespace glu = strix::ops::glu;
namespace a8 = strix::moe_q4k_a8;
namespace dcr = strix::attn_core::cache_rows;
namespace gi = strix::attn::group_indexer;
using strix::hy4::preset::indexer;

void check(hipError_t e, const char* what) { strix::hip_check_prefixed("hy4 spec binder: ", e, what); }

// A position closes its indexer group on the group's last slot (hy4_hip_rows.hpp rows::closes_group).
constexpr bool closes_group(std::uint32_t p) { return (p + 1U) % hb::kIdxRatio == 0U; }

// ---- argument bytes and thunks ------------------------------------------------------------------------------------
// A binder's arguments: a trivially copyable struct with run(stream); the thunk copies it out of the Program bytes.
template <class A>
void thunk(std::span<const std::byte> bytes, const Grid&, void* stream) {
    static_assert(std::is_trivially_copyable_v<A>);
    if (bytes.size() != sizeof(A)) throw std::invalid_argument("hy4 spec binder: argument bytes");
    A a;
    std::memcpy(&a, bytes.data(), sizeof(A));
    a.run(static_cast<hipStream_t>(stream));
}

template <class A>
constexpr bool reads_host_step(const A& a) noexcept {
    if constexpr (requires { a.step; }) {
        return a.step != nullptr;
    } else {
        return false;
    }
}

template <class A>
KernelBinding bound(const A& a, const LoweredStage& stage, unsigned kernels = 1U) {
    KernelBinding k;
    k.fn = &thunk<A>;
    k.args.resize(sizeof(A));
    std::memcpy(k.args.data(), &a, sizeof(A));
    k.identity = stage.entry ? std::string(stage.entry->identity) : "hip-native-" + stage.stage;
    k.exact_identity = k.identity + "/hy4/" + stage.stage;
    k.predicted.launches = kernels;
    // Launches that branch on or read per-step host state (HipStepHost) must stay eager until indirected.
    k.capturable = !reads_host_step(a);
    return k;
}

// Copies the input row into the output when the arena gave them different buffers (the forward runs in place).
void inplace(const void* in, void* out, std::uint64_t bytes, hipStream_t s) {
    if (in != out && bytes != 0U) check(hipMemcpyAsync(out, in, bytes, hipMemcpyDeviceToDevice, s), "in-place copy");
}

std::uint64_t row_bytes(std::uint32_t type, std::uint64_t width) {
    const auto g = strix::gguf::tensor_type_geometry(type);
    if (!g || g->block_elements == 0U) throw std::invalid_argument("hy4 spec binder: row bytes of a GGUF type");
    return width / g->block_elements * g->block_bytes;
}

// ---- per-binder context --------------------------------------------------------------------------------------------
struct Site {
    const HipBindContext& ctx;
    const Hy4BindState& st;
    const LaunchBindingRequest& rq;
    const LoweredStage& stage;
    std::int32_t layer;
    [[nodiscard]] const strix::hy4::Config& c() const { return *st.config; }
    template <class T = float> [[nodiscard]] T* port(unsigned p) const { return static_cast<T*>(port_address(ctx, rq, p)); }
    template <class T = float> [[nodiscard]] T* in(unsigned i) const { return port<T>(i); }
    template <class T = float> [[nodiscard]] T* out() const { return port<T>(4U); }
    [[nodiscard]] HipDeviceTensor w(std::string_view symbol) const { return ctx.weight(symbol, layer); }
    [[nodiscard]] bool indexed() const { return layer >= 0 && c().indexed.at(static_cast<std::size_t>(layer)) != 0U; }
    [[nodiscard]] std::uint32_t heads() const { return c().heads.at(static_cast<std::size_t>(layer)); }
    [[nodiscard]] std::uint64_t out_bytes() const {
        const auto id = rq.launch.stages.front().output;
        return id == no_buffer ? 0U : rq.buffers[id].layout.row_bytes;
    }
    [[nodiscard]] hb::LayerCaches caches() const { return hb::layer_caches(c(), static_cast<std::uint32_t>(layer), st.context, 1U); }
};

Site site_of(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto& inst = rq.plan.instances.at(rq.launch.stages.front().instance);
    if (!st.config) throw std::invalid_argument("hy4 spec binder: no model config");
    return {ctx, st, rq, stage, inst.layer};
}

// ---- launch arguments, one struct per production call form ----------------------------------------------------------
struct EmbedArgs {  // step(): four copies of the token's row (one per hc stream), fp32
    const void* table;
    std::uint32_t type, hidden, vocab;
    float* out;
    const HipStepHost* step;
    void run(hipStream_t s) const {
        const std::array<std::uint32_t, 4> four{step->token, step->token, step->token, step->token};
        launch_hip_embedding_rows({table, type, hidden, vocab}, HipActivationStorage::fp32, four, out, hidden, s);
        check(hipGetLastError(), "embedding");
    }
};

struct RoundArgs {  // glu::launch_epilogue<bf16>(y, nullptr, n, n, y)
    const float* in;
    float* out;
    std::uint64_t n;
    void run(hipStream_t s) const { glu::launch_epilogue<glu::Round::bf16>(in, nullptr, n, n, out, s); }
};

struct NormArgs {  // norm(): rmsnorm_kernel<NormTraits, 256> on one row of n; prefix rows copy the row first
    const float* in;
    float* out;
    const float* weight;
    std::uint32_t n;
    float eps;
    std::uint64_t copy_bytes;  // != 0: in place on a prefix of a wider row (kv latent)
    void run(hipStream_t s) const {
        const float* x = in;
        if (copy_bytes) {
            inplace(in, out, copy_bytes, s);
            x = out;
        }
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(strix::ops::norm::rmsnorm_kernel<hb::NormTraits, 256>), dim3(1), dim3(256), 0, s,
                             x, weight, 0, n, eps, out);
        check(hipGetLastError(), "rmsnorm");
    }
};

struct Q8LinearArgs {  // linear(): q8_rows LinearF32, bf16 store epilogue, optional bias
    const std::uint8_t* weights;
    const float* x;
    float* y;
    const float* bias;
    std::uint32_t width, outputs;
    const HipStepHost* step;
    std::uint32_t skip_token;  // Engram: the pad token skips the stage (the forward returns before it)
    void run(hipStream_t s) const {
        if (step && step->token == skip_token) return;
        strix::q8_rows::LinearF32 site{};
        site.input[0] = x;
        site.segments = strix::q8_rows::segments({{weights, outputs}});
        site.width = width;
        site.outputs = outputs;
        site.out = y;
        site.bias = bias;
        site.round = true;
        strix::q8_rows::launch(site, false, s);
        check(hipGetLastError(), "q8 rows");
    }
};

struct DenseRowsArgs {  // linear(..., round = false) of an F32 / BF16 tensor: launch_hip_dense_rows
    const void* weights;
    std::uint32_t type, width, outputs;
    const float* x;
    float* y;
    void run(hipStream_t s) const {
        HipDenseRowsView v;
        v.x = x;
        v.input = HipActivationStorage::fp32;
        v.weights = weights;
        v.ggml_type = type;
        v.width = width;
        v.outputs = outputs;
        v.out = y;
        launch_hip_dense_rows(v, s);
        check(hipGetLastError(), "dense rows");
    }
};

struct HeadsArgs {  // q8_rows::launch_heads_f32 (K_b absorb / V_b up)
    const std::uint8_t* weights;
    std::uint32_t heads, width, head_outputs, x_stride, y_stride;
    const float* x;
    float* y;
    void run(hipStream_t s) const {
        strix::q8_rows::launch_heads_f32(weights, heads, width, head_outputs, x, x_stride, y, y_stride, s);
        check(hipGetLastError(), "q8 heads");
    }
};

struct RopeArgs {  // ops::rope::launch<bf16>, in place
    const float* in;
    float* out;
    std::uint64_t bytes;
    strix::ops::rope::View v;  // v.x = out
    const HipStepHost* step;
    bool group_close_only;     // the pooled key rotates only on a group's last slot (index_group)
    void run(hipStream_t s) const {
        if (group_close_only && !closes_group(step->position)) return;
        inplace(in, out, bytes, s);
        strix::ops::rope::launch<strix::ops::rope::Round::bf16>(v, s);
        check(hipGetLastError(), "rope");
    }
};

struct StoreArgs {  // attn_core::cache_rows::store_rows
    dcr::StoreArgs a;
    const HipStepHost* step;
    bool group_close_only;
    void run(hipStream_t s) const {
        if (group_close_only && !closes_group(step->position)) return;
        check(dcr::store_rows(a, s), "cache row store");
    }
};

struct CopyTailArgs {  // q rope tail into the absorbed query rows (hipMemcpy2DAsync), after the absorbed rows
    const float* q;
    const float* qfull_in;
    float* qfull;
    std::uint32_t heads, qk, nope, rope, row, kl;
    void run(hipStream_t s) const {
        inplace(qfull_in, qfull, std::uint64_t{heads} * row * 4U, s);
        check(hipMemcpy2DAsync(qfull + kl, row * 4U, q + nope, qk * 4U, rope * 4U, heads, hipMemcpyDeviceToDevice, s),
              "q rope copy");
    }
};

struct ClearArgs {  // hipMemsetAsync (score histogram)
    void* p;
    std::uint64_t bytes;
    void run(hipStream_t s) const { check(hipMemsetAsync(p, 0, bytes, s), "clear"); }
};

struct EngramRowsArgs {  // engram(): host hash + host page read into the pinned slot, then the upload
    const Hy4BindState* st;
    std::int32_t layer;
    std::uint8_t* host;
    std::uint64_t bytes;
    std::uint8_t* out;
    const HipStepHost* step;
    std::uint32_t pad;
    void run(hipStream_t s) const {
        if (step->token == pad) return;
        st->engram_read(layer, *step, std::span(host, bytes));
        check(hipMemcpyAsync(out, host, bytes, hipMemcpyHostToDevice, s), "engram rows upload");
    }
};

struct EngramPrepArgs {
    strix::engram::RowPrepView v;
    const HipStepHost* step;
    std::uint32_t pad;
    void run(hipStream_t s) const {
        if (step->token == pad) return;
        strix::engram::hip::enqueue_row_prep<strix::engram::RowPrepForm::head_rms_bf16, strix::engram::RowScale::none, 96U>(v, s);
        check(hipGetLastError(), "engram row prep");
    }
};

struct EngramInjectArgs {
    strix::engram::InjectView v;  // v.stream = out
    const float* in;
    std::uint64_t bytes;
    const HipStepHost* step;
    std::uint32_t pad;
    void run(hipStream_t s) const {
        inplace(in, v.stream, bytes, s);
        if (step->token == pad) return;  // masked position: the stream is unchanged
        strix::engram::hip::enqueue_inject<strix::engram::InjectForm::normalized_bf16>(v, s);
        check(hipGetLastError(), "engram inject");
    }
};

template <hcs::Spec S>
struct MixesArgs {
    const float* x;
    const float *fn, *base, *scale;
    hcc::MixRow<S>* mix;
    float* partial;
    std::uint32_t hidden;
    float hc_eps, rms_eps;
    void run(hipStream_t s) const {
        check(hcc::enqueue_mixes<S>(x, fn, base, scale, 1U, hidden, 1U, hc_eps, rms_eps, mix, partial, s), "hc mixes");
    }
};
template <hcs::Spec S>
struct CollapseArgs {
    const float* x;
    const hcc::MixRow<S>* mix;
    float* u;
    std::uint32_t hidden;
    void run(hipStream_t s) const { check(hcc::enqueue_collapse<S>(x, mix, 1U, hidden, u, s), "hc collapse"); }
};
struct ExpandArgs {
    const float* f;
    const float* x;
    const hcc::MixRow<hb::kSub>* mix;
    float* out;
    std::uint32_t hidden;
    void run(hipStream_t s) const {
        check(hcc::enqueue_expand<hb::kSub>(hcc::SubSum{f, nullptr, nullptr}, x, mix, 1U, hidden, out, s), "hc expand");
    }
};

struct PoolArgs {  // index_group(): the group pool of the shared core (Q8_0 compressor weights)
    hb::PoolView v;
    const HipStepHost* step;
    void run(hipStream_t s) const {
        if (!closes_group(step->position)) return;
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(strix::attn_core::group_pool::pool_groups_kernel<hb::PoolView>), dim3(1),
                             dim3(hb::kIdxDim), 0, s, v);
        check(hipGetLastError(), "group pool");
    }
};

struct ScoreArgs {  // index_select(): EXACT score scan over the visible groups (grid from the host position)
    const std::uint16_t* gkeys;
    const std::uint32_t* dpos;
    const float* iq;
    const float* hw;
    std::uint32_t* skeys;
    std::uint32_t group_cap;
    std::uint32_t* hist;
    const HipStepHost* step;
    void run(hipStream_t s) const {
        namespace gs = strix::attn_core::group_scan;
        const unsigned P = gi::visible_groups(indexer, step->position);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(gs::score_kernel<hb::ScanView>), dim3((P + gs::kThreads - 1U) / gs::kThreads, 1U),
                             dim3(gs::kThreads), 0, s, hb::ScanRows{gkeys, dpos}, iq, hw, skeys, group_cap, hist);
        check(hipGetLastError(), "group score");
    }
};

struct SelectArgs {
    const std::uint32_t* dpos;
    const std::uint32_t* skeys;
    std::uint32_t group_cap;
    const std::uint32_t* hist;
    std::uint32_t *list, *count;
    void run(hipStream_t s) const {
        strix::attn_core::group_select::enqueue_select<hb::SelectView>(strix::attn_core::group_select::PositionRows{dpos}, 1U, skeys,
                                                                       group_cap, hist, list, count, s);
        check(hipGetLastError(), "group select");
    }
};

enum class Flash : std::uint32_t { dense, select, window };
struct FlashArgs {  // attention(): the sparse MLA flash over the latent cache, one node
    Flash form;
    const std::uint16_t* latent;
    const std::uint32_t* iota;
    std::uint32_t* list_n;         // dense: device list length the host writes
    std::uint32_t* host_list_n;    // dense: pinned slot of this layer
    const std::uint32_t* ilist;    // select
    const std::uint32_t* icount;   // select
    std::uint32_t context, window, ring;
    const std::uint16_t* qt;
    const float* sinks;
    float* out;
    const HipStepHost* step;
    void run(hipStream_t s) const {
        const std::uint32_t pos = step->position, keys = pos + 1U;
        if (form == Flash::dense) {
            *host_list_n = keys;
            check(hipMemcpyAsync(list_n, host_list_n, 4, hipMemcpyHostToDevice, s), "list length");
            hb::DsaPolicy::Args a{latent, iota, list_n, context, 0U, 0U, 0U, qt, sinks, out};
            strix::attn_core::sparse::launch_flash_rows<hb::DsaPolicy, 32U>(a, hb::DsaSpec::kGroups, s, keys);
        } else if (form == Flash::select) {
            hb::DsaPolicy::Args a{latent, ilist, icount, hb::kIndexListStride, 0U, 0U, 0U, qt, sinks, out};
            strix::attn_core::sparse::launch_flash_rows<hb::DsaPolicy, 32U>(a, hb::DsaSpec::kGroups, s, hb::index_list_tokens(pos));
        } else {
            hb::SwaPolicy::Args a{latent, nullptr, nullptr, 0U, pos, window, ring - 1U, qt, sinks, out};
            strix::attn_core::sparse::launch_flash_rows<hb::SwaPolicy, 32U>(a, hb::SwaSpec::kGroups, s, std::min(keys, window));
        }
        check(hipGetLastError(), "flash");
    }
};

struct SigmoidGateArgs {
    const float* o;
    const float* gate;
    float* out;
    std::uint64_t n;
    void run(hipStream_t s) const { glu::launch_sigmoid_gate<glu::DeclaredExp, glu::Round::bf16>(o, gate, n, out, s); }
};

struct SwigluArgs {
    const float *g, *u;
    float* out;
    std::uint64_t n;
    void run(hipStream_t s) const { glu::launch_swiglu<glu::DeclaredExp, glu::Round::bf16>(g, u, n, glu::no_clamp, out, s); }
};

struct RouteArgs {
    const float* logits;
    const float* bias;
    std::uint32_t* ids;
    float* w;
    void run(hipStream_t s) const {
        strix::moe_core::enqueue_route_wave<strix::hy4::preset::route, glu::DeclaredExp>(logits, bias, ids, w, 1U, s);
        check(hipGetLastError(), "route");
    }
};

a8::DeviceBytes dev(const void* p, std::uint64_t bytes) { return {reinterpret_cast<std::uintptr_t>(p), bytes}; }

struct GateUpArgs {  // ffn(): a8::enqueue_probe over the routed slots
    const float* z;
    const std::uint8_t *wg, *wu;
    std::uint64_t wg_bytes, wu_bytes;
    std::uint32_t gate_type, up_type;
    const std::uint32_t* ids;
    std::int8_t* codes;
    float *deltas, *sums;
    std::uint32_t* status;
    float* out;
    std::uint32_t latent, ff, experts, top_k;
    void run(hipStream_t s) const {
        a8::Request rq;
        rq.enabled = true;
        rq.approved_numerical_identity = a8::numerical_identity_for_gate_type(gate_type);
        rq.input = a8::InputKind::fp32;
        rq.shape = {latent, ff, experts, top_k, 1U};
        rq.gate_type = gate_type;
        rq.up_type = up_type;
        const std::uint64_t L = latent, K = top_k, I = ff;
        a8::Bindings b{dev(z, L * 4U), dev(wg, wg_bytes), dev(wu, wu_bytes), dev(ids, K * 4U), dev(codes, L),
                       dev(deltas, L / 32U * 4U), dev(sums, L / 32U * 4U), dev(status, 4U), dev(out, K * 2U * I * 4U)};
        a8::enqueue_probe(rq, b, s);
        check(hipGetLastError(), "a8 gate/up");
    }
};

struct DownArgs {  // ffn(): activation quantize + rawdots (2 launches)
    const float* act;
    const std::uint8_t* wd;
    std::uint64_t wd_bytes;
    std::uint32_t type;
    const std::uint32_t* ids;
    std::int8_t* codes;
    float *deltas, *sums;
    float* raw;
    std::uint32_t* status;
    std::uint32_t latent, ff, experts, top_k;
    float swiglu_limit;
    void run(hipStream_t s) const {
        a8::DownRequest dq;
        dq.enabled = true;
        dq.approved_numerical_identity = a8::down_numerical_identity(type);
        dq.shape = {latent, ff, experts, top_k};
        dq.weight_type = type;
        dq.swiglu_limit = swiglu_limit;
        const std::uint64_t K = top_k, I = ff, L = latent;
        a8::DownBindings db{dev(act, K * 2U * I * 4U), dev(wd, wd_bytes), dev(ids, K * 4U), dev(codes, K * I),
                            dev(deltas, K * I / 32U * 4U), dev(sums, K * I / 32U * 4U), dev(raw, K * L * 4U), dev(status, 4U),
                            {0U, 0U}};
        a8::enqueue_down_activation_quantize(dq, db, s);
        a8::enqueue_down_rawdots(dq, db, s);
        check(hipGetLastError(), "a8 down");
    }
};

struct CombineArgs {  // ffn(): expert merge (rounded expert outputs, decode_fuse) or routed + shared
    bool experts;
    const float* w;
    const float *eo, *shared;
    float* y;
    void run(hipStream_t s) const {
        if (experts)
            strix::moe_core::enqueue_combine_rounded_eo<strix::moe::CombineForm::bf16_steps, 16U, 1536U>(w, eo, nullptr, y, 1U, s);
        else
            strix::moe_core::enqueue_combine<strix::moe::CombineForm::bf16_steps, 1U, 3072U>(nullptr, eo, shared, y, 1U, s);
        check(hipGetLastError(), "moe combine");
    }
};

struct GreedyArgs {  // step(): the shared device greedy row, then the pick into the executor's output row
    const float* logits;
    std::uint32_t vocab;
    std::uint8_t* partials;
    std::uint64_t partial_bytes;
    HipGreedyRowsReply* reply;  // device
    HipStepOut* out;
    void run(hipStream_t s) const {
        const ExecutionBufferAddress lg{{}, reinterpret_cast<std::uintptr_t>(logits), std::uint64_t{vocab} * 4U, 0U};
        const ExecutionBufferAddress pa{{}, reinterpret_cast<std::uintptr_t>(partials), partial_bytes, 0U};
        enqueue_hip_greedy_rows_device(std::span<const ExecutionBufferAddress>(&lg, 1U), vocab, pa, reply, s);
        check(hipMemcpyAsync(&out->id, &reply->token, 4, hipMemcpyDeviceToDevice, s), "pick id");
        check(hipMemcpyAsync(&out->status, &reply->status, 4, hipMemcpyDeviceToDevice, s), "pick status");
    }
};

// ---- binders ------------------------------------------------------------------------------------------------------
using Bind = KernelBinding (*)(const HipBindContext&, const Hy4BindState&, const LaunchBindingRequest&, const LoweredStage&);

KernelBinding bind_embedding(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    const auto te = s.w("token_embd");
    return bound(EmbedArgs{te.data, te.type, s.c().hidden, s.c().vocab, s.out(), ctx.step}, stage);
}

KernelBinding bind_round(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    return bound(RoundArgs{s.in(0), s.out(), s.out_bytes() / 4U}, stage);
}

KernelBinding bind_norm(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    const auto& c = s.c();
    const auto& id = stage.stage;
    std::string_view weight;
    std::uint32_t n = c.hidden;
    std::uint64_t copy = 0;
    if (id == "attn_norm") weight = "attn_norm";
    else if (id == "ffn_norm") weight = "ffn_norm";
    else if (id == "post_attn_norm") weight = "post_attention_norm";
    else if (id == "post_ffn_norm") weight = "post_ffw_norm";
    else if (id == "final_norm") weight = "output_norm";
    else if (id == "q_a_norm") { weight = "attn_q_a_norm"; n = c.q_lora; }
    else if (id == "index_k_norm") { weight = "indexer_k_norm"; n = c.index_dim; }
    else if (id == "kv_a_norm") { weight = "attn_kv_a_norm"; n = c.kv_lora; copy = std::uint64_t{c.kv_lora + c.qk_rope} * 4U; }
    else throw std::invalid_argument("hy4 spec binder: no norm form for " + id);
    return bound(NormArgs{s.in(0), s.out(), s.w(weight).f(), n, c.rms_eps, copy}, stage);
}

// Q8_0 linear stages: symbol, width, outputs of the forward's call
KernelBinding bind_q8(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    const auto& c = s.c();
    const auto& id = stage.stage;
    const std::uint32_t H = s.layer >= 0 ? s.heads() : 0U, qk = c.qk_nope + c.qk_rope, vd = c.v_head;
    struct Form { std::string_view w; std::uint32_t width, outputs; };
    Form f{};
    const float* bias = nullptr;
    std::uint32_t skip = ~0U;
    if (id == "gate_dsa" || id == "gate_swa") f = {"attn_gate", c.hidden, H * vd};
    else if (id == "q_a") f = {"attn_q_a", c.hidden, c.q_lora};
    else if (id == "q_b_dsa" || id == "q_b_swa") f = {"attn_q_b", c.q_lora, H * qk};
    else if (id == "kv_a") f = {"attn_kv_a_mqa", c.hidden, c.kv_lora + c.qk_rope};
    else if (id == "index_k") f = {"indexer_attn_k", c.hidden, c.index_dim};
    else if (id == "index_q") f = {"indexer_attn_q_b", c.q_lora, c.index_heads * c.index_dim};
    else if (id == "o_proj_dsa" || id == "o_proj_swa") f = {"attn_output", H * vd, c.hidden};
    else if (id == "dense_gate") f = {"ffn_gate", c.hidden, c.dense_ff};
    else if (id == "dense_up") f = {"ffn_up", c.hidden, c.dense_ff};
    else if (id == "dense_down") f = {"ffn_down", c.dense_ff, c.hidden};
    else if (id == "routed_down") f = {"ffn_routed_down", c.hidden, c.latent};
    else if (id == "shared_gate") f = {"ffn_gate_shexp", c.hidden, c.shared_ff};
    else if (id == "shared_up") f = {"ffn_up_shexp", c.hidden, c.shared_ff};
    else if (id == "routed_up") f = {"ffn_routed_up", c.latent, c.hidden};
    else if (id == "shared_down") f = {"ffn_down_shexp", c.shared_ff, c.hidden};
    else if (id == "engram_kv") {
        f = {"engram_kv", c.engram_heads() * c.engram_dim, 5U * c.hidden};
        bias = s.w("engram_kv_b").f();
        skip = c.pad_token;
    } else throw std::invalid_argument("hy4 spec binder: no Q8_0 linear form for " + id);
    const auto t = s.w(f.w);
    if (t.type != strix::hip_ggml::type_q8_0 || t.bytes != row_bytes(t.type, f.width) * f.outputs)
        throw std::invalid_argument("hy4 spec binder: shape / type of " + std::string(f.w));
    return bound(Q8LinearArgs{t.data, s.in(0), s.out(), bias, f.width, f.outputs, skip == ~0U ? nullptr : ctx.step, skip}, stage);
}

KernelBinding bind_dense(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    const auto& c = s.c();
    const auto& id = stage.stage;
    if (id == "router") {
        const auto t = s.w("ffn_gate_inp");
        return bound(DenseRowsArgs{t.data, t.type, c.hidden, c.experts, s.in(0), s.out()}, stage);
    }
    if (id == "index_weights") {
        const auto t = s.w("indexer_proj");
        return bound(DenseRowsArgs{t.data, t.type, c.hidden, c.index_heads, s.in(0), s.out()}, stage);
    }
    if (id == "head") {
        const auto t = s.w("output");
        return bound(DenseRowsArgs{t.data, t.type, c.hidden, c.vocab, s.in(0), s.out()}, stage);
    }
    throw std::invalid_argument("hy4 spec binder: no dense rows form for " + id);
}

KernelBinding bind_heads(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    const auto& c = s.c();
    const std::uint32_t H = s.heads(), qk = c.qk_nope + c.qk_rope, kl = c.kv_lora, row = kl + c.qk_rope, vd = c.v_head;
    if (stage.stage.starts_with("q_absorb")) {  // q_lat[h] = K_b[h] q_nope[h]: rows of the absorbed query (stride row)
        const auto kb = s.w("attn_k_b");
        return bound(HeadsArgs{kb.data, H, c.qk_nope, kl, qk, row, s.in(0), s.out()}, stage);
    }
    if (stage.stage.starts_with("v_up")) {
        const auto vb = s.w("attn_v_b");
        return bound(HeadsArgs{vb.data, H, kl, vd, kl, vd, s.in(0), s.out()}, stage);
    }
    throw std::invalid_argument("hy4 spec binder: no heads form for " + stage.stage);
}

KernelBinding bind_rope(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    const auto& c = s.c();
    const bool idx = s.indexed();
    const float* cs = idx ? st.cos_idx : st.cos_swa;
    const float* sn = idx ? st.sin_idx : st.sin_swa;
    const std::uint32_t qk = c.qk_nope + c.qk_rope, kl = c.kv_lora, row = kl + c.qk_rope, rope = c.qk_rope;
    float* out = s.out();
    strix::ops::rope::View v;
    bool group = false;
    const auto& id = stage.stage;
    if (id == "q_rope") {
        const std::uint32_t H = s.heads();
        v = {out, 1U, H, H * qk, qk, c.qk_nope, rope / 2U, cs, sn, st.device_position, false};
    } else if (id == "kv_rope") {
        v = {out, 1U, 1U, row, row, kl, rope / 2U, cs, sn, st.device_position, false};
    } else if (id == "index_pool_rope") {
        v = {out, 1U, 1U, hb::kIdxDim, hb::kIdxDim, hb::kIdxDim / 2U, hb::kIdxDim / 4U, st.cos_idx, st.sin_idx, st.device_position + 1, false};
        group = true;
    } else if (id == "index_q_rope") {
        v = {out, 1U, hb::kIdxHeads, hb::kIdxHeads * hb::kIdxDim, hb::kIdxDim, hb::kIdxDim / 2U, hb::kIdxDim / 4U, st.cos_idx, st.sin_idx,
             st.device_position, false};
    } else throw std::invalid_argument("hy4 spec binder: no rope form for " + id);
    return bound(RopeArgs{s.in(0), out, s.out_bytes(), v, ctx.step, group}, stage);
}

KernelBinding bind_store(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    const auto& c = s.c();
    const auto l = static_cast<std::size_t>(s.layer);
    const std::uint32_t row = c.kv_lora + c.qk_rope;
    const auto k = s.caches();
    const auto& id = stage.stage;
    if (id == "latent_store")
        return bound(StoreArgs{{s.in(0), row, st.device_position, 0U, 1U, k.latent, st.latent.at(l), st.flag}, ctx.step, false}, stage);
    if (id == "index_key_store")
        return bound(StoreArgs{{s.in(0), hb::kIdxDim, st.device_position, 0U, 1U, k.token_keys, st.token_keys.at(l), st.flag}, ctx.step, false},
                     stage);
    if (id == "index_group_store")
        return bound(StoreArgs{{s.in(0), hb::kIdxDim, st.device_position + 2, 0U, 1U, {hb::kIdxDim, 0U}, st.group_keys.at(l), st.flag},
                               ctx.step, true},
                     stage);
    if (id == "q_image") {
        const std::uint32_t H = s.heads();
        return bound(StoreArgs{{s.in(0), row, nullptr, 0U, H, {row, 0U}, st.query_image, st.flag}, ctx.step, false}, stage);
    }
    throw std::invalid_argument("hy4 spec binder: no store form for " + id);
}

KernelBinding bind_native(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    const auto& c = s.c();
    const auto& id = stage.stage;
    if (id == "q_rope_tail") {
        const std::uint32_t H = s.heads(), qk = c.qk_nope + c.qk_rope, kl = c.kv_lora, row = kl + c.qk_rope;
        return bound(CopyTailArgs{s.in(0), s.in(1), s.out(), H, qk, c.qk_nope, c.qk_rope, row, kl}, stage);
    }
    if (id == "index_hist_clear") return bound(ClearArgs{st.hist, 256U * sizeof(std::uint32_t)}, stage);
    if (id == "engram_rows") {
        const auto ordinal = static_cast<std::size_t>(
            std::find(c.engram_layers.begin(), c.engram_layers.end(), static_cast<std::uint32_t>(s.layer)) - c.engram_layers.begin());
        if (ordinal >= c.engram_layers.size() || !st.engram_read || !st.engram_stage)
            throw std::invalid_argument("hy4 spec binder: Engram rows without a reader / staging");
        const std::uint64_t slot = std::uint64_t{c.engram_heads()} * c.engram_dim;
        return bound(EngramRowsArgs{&st, s.layer, st.engram_stage + ordinal * slot, slot, s.out<std::uint8_t>(), ctx.step, c.pad_token}, stage);
    }
    throw std::invalid_argument("hy4 spec binder: no native form for " + id);
}

KernelBinding bind_engram_prep(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    const auto& c = s.c();
    strix::engram::RowPrepView pv;
    pv.form = strix::engram::RowPrepForm::head_rms_bf16;
    pv.fmt = strix::engram::RowFormat{96U, strix::engram::RowScale::none};
    pv.rows = s.in<std::uint8_t>(0);
    pv.row_count = c.engram_heads();
    pv.out = s.out();
    pv.norm_weight = s.w("engram_lookup_norm").f();
    pv.heads = c.engram_heads();
    pv.eps = c.engram_norm_eps;
    return bound(EngramPrepArgs{pv, ctx.step, c.pad_token}, stage);
}

KernelBinding bind_engram_inject(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    const auto& c = s.c();
    const auto w1 = st.engram_w1.find(s.layer);
    if (w1 == st.engram_w1.end()) throw std::invalid_argument("hy4 spec binder: no Engram copy scale / gamma for the layer");
    strix::engram::InjectView iv;
    iv.form = strix::engram::InjectForm::normalized_bf16;
    iv.stream = s.out();
    iv.kv = s.in(1);
    iv.w0 = s.w("engram_gate").f();
    iv.w1 = w1->second;
    iv.rows = 1;
    iv.hidden = c.hidden;
    iv.copies = 4;
    iv.eps = c.engram_norm_eps;
    return bound(EngramInjectArgs{iv, s.in(0), s.out_bytes(), ctx.step, c.pad_token}, stage);
}

KernelBinding bind_mixes(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    const auto& c = s.c();
    const auto& id = stage.stage;
    if (id == "hc_head_mix")
        return bound(MixesArgs<hb::kHead>{s.in(0), s.w("output_hc_fn").f(), s.w("output_hc_base").f(), s.w("output_hc_scale").f(),
                                          s.out<hcc::MixRow<hb::kHead>>(), st.hc_partial, c.hidden, c.hc_eps, c.rms_eps},
                     stage);
    const std::string p = id == "hc_attn_mix" ? "hc_attn" : id == "hc_ffn_mix" ? "hc_ffn" : "";
    if (p.empty()) throw std::invalid_argument("hy4 spec binder: no hc mix form for " + id);
    return bound(MixesArgs<hb::kSub>{s.in(0), s.w(p + "_fn").f(), s.w(p + "_base").f(), s.w(p + "_scale").f(),
                                     s.out<hcc::MixRow<hb::kSub>>(), st.hc_partial, c.hidden, c.hc_eps, c.rms_eps},
                 stage);
}

KernelBinding bind_collapse(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    if (stage.stage == "hc_head_collapse")
        return bound(CollapseArgs<hb::kHead>{s.in(0), s.in<hcc::MixRow<hb::kHead>>(1), s.out(), s.c().hidden}, stage);
    return bound(CollapseArgs<hb::kSub>{s.in(0), s.in<hcc::MixRow<hb::kSub>>(1), s.out(), s.c().hidden}, stage);
}

KernelBinding bind_expand(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    return bound(ExpandArgs{s.in(0), s.in(1), s.in<hcc::MixRow<hb::kSub>>(2), s.out(), s.c().hidden}, stage);
}

KernelBinding bind_pool(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    const auto& c = s.c();
    const auto l = static_cast<std::size_t>(s.layer);
    constexpr std::uint64_t q8_square = std::uint64_t{hb::kIdxDim} * (hb::kIdxDim / 32U) * 34U;
    const auto wv = s.w("indexer_compressor_value"), wg = s.w("indexer_compressor_gate");
    if (wv.type != strix::hip_ggml::type_q8_0 || wg.type != strix::hip_ggml::type_q8_0 || wv.bytes != q8_square || wg.bytes != q8_square)
        throw std::invalid_argument("hy4 spec binder: compressor weights are not Q8_0 [128][128]");
    const hb::PoolView v{st.token_keys.at(l), s.caches().token_keys.ring, st.device_position + 2,
                         hb::Q8Ape{wv.data, wg.data, s.w("indexer_compressor_ape").f(), s.w("indexer_compressor_norm").f(), c.rms_eps},
                         s.out()};
    return bound(PoolArgs{v, ctx.step}, stage);
}

KernelBinding bind_score(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    return bound(ScoreArgs{st.group_keys.at(static_cast<std::size_t>(s.layer)), st.device_position, s.in(0), s.in(1), st.score_keys,
                           st.group_cap, st.hist, ctx.step},
                 stage);
}

KernelBinding bind_select(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    (void)site_of(ctx, st, rq, stage);
    return bound(SelectArgs{st.device_position, st.score_keys, st.group_cap, st.hist, st.index_list, st.index_count}, stage);
}

KernelBinding bind_flash(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    const auto& c = s.c();
    const auto l = static_cast<std::size_t>(s.layer);
    const auto& id = stage.stage;
    const Flash form = id == "attend_dense" ? Flash::dense : id == "attend_dsa" ? Flash::select : Flash::window;
    if (form == Flash::window && s.indexed()) throw std::invalid_argument("hy4 spec binder: window flash on an indexed layer");
    if (s.heads() != (form == Flash::window ? 64U : 32U)) throw std::invalid_argument("hy4 spec binder: head count outside the flash presets");
    return bound(FlashArgs{form, st.latent.at(l), st.iota, st.list_n, st.host_list_n + l, st.index_list, st.index_count, st.context,
                           c.window, s.caches().latent.ring, st.query_image, s.w("attn_sinks").f(), s.out(), ctx.step},
                 stage);
}

KernelBinding bind_sigmoid(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    return bound(SigmoidGateArgs{s.in(0), s.in(1), s.out(), std::uint64_t{s.heads()} * s.c().v_head}, stage);
}

KernelBinding bind_swiglu(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    const auto& c = s.c();
    const std::uint64_t ff = stage.stage == "dense_act" ? c.dense_ff : c.shared_ff;
    if (stage.stage != "dense_act" && stage.stage != "shared_act")
        throw std::invalid_argument("hy4 spec binder: no swiglu form for " + stage.stage);
    return bound(SwigluArgs{s.in(0), s.in(1), s.out(), ff}, stage);
}

KernelBinding bind_route(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    auto* ids = s.out<std::uint32_t>();
    return bound(RouteArgs{s.in(0), s.w("exp_probs_b_bias").f(), ids, reinterpret_cast<float*>(ids + s.c().top_k)}, stage);
}

KernelBinding bind_gate_up(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    const auto& c = s.c();
    const auto wg = s.w("ffn_gate_exps"), wu = s.w("ffn_up_exps");
    std::uint32_t* const status = st.expert_status + 8U * static_cast<std::size_t>(s.layer);
    return bound(GateUpArgs{s.in(0), wg.data, wu.data, wg.bytes, wu.bytes, wg.type, wu.type, s.in<std::uint32_t>(1), st.gate_codes,
                            st.gate_deltas, st.gate_sums, status, s.out(), c.latent, c.expert_ff, c.experts, c.top_k},
                 stage);
}

KernelBinding bind_down(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    const auto& c = s.c();
    const auto wd = s.w("ffn_down_exps");
    std::uint32_t* const status = st.expert_status + 8U * static_cast<std::size_t>(s.layer) + 4U;
    return bound(DownArgs{s.in(0), wd.data, wd.bytes, wd.type, s.in<std::uint32_t>(1), st.down_codes, st.down_deltas, st.down_sums, s.out(),
                          status, c.latent, c.expert_ff, c.experts, c.top_k, c.swiglu_limit},
                 stage, 2U);
}

KernelBinding bind_combine(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    if (stage.stage == "expert_merge") {
        const auto* routes = s.in<std::uint32_t>(1);
        return bound(CombineArgs{true, reinterpret_cast<const float*>(routes + s.c().top_k), s.in(0), nullptr, s.out()}, stage);
    }
    if (stage.stage == "ffn_merge") return bound(CombineArgs{false, nullptr, s.in(0), s.in(1), s.out()}, stage);
    throw std::invalid_argument("hy4 spec binder: no combine form for " + stage.stage);
}

KernelBinding bind_greedy(const HipBindContext& ctx, const Hy4BindState& st, const LaunchBindingRequest& rq, const LoweredStage& stage) {
    const auto s = site_of(ctx, st, rq, stage);
    if (!ctx.step_output || !st.greedy_reply || !st.greedy_partials) throw std::invalid_argument("hy4 spec binder: greedy without scratch");
    return bound(GreedyArgs{s.in(0), s.c().vocab, st.greedy_partials, st.greedy_bytes, st.greedy_reply, ctx.step_output}, stage);
}

struct Entry {
    HipBinderName name;
    Bind bind;
};
// The same (symbol, mode) list as hy4_binder_launchers() (hip_stage_binders.cpp), in the same order.
constexpr Entry kEntries[] = {
    {{"strix::launch_hip_embedding_rows", "fp32.copies"}, bind_embedding},
    {{"strix::ops::glu::launch_epilogue", "round_bf16"}, bind_round},
    {{"strix::ops::norm::rmsnorm_kernel", "fp32_gain.256"}, bind_norm},
    {{"strix::q8_rows::launch", "linear_f32"}, bind_q8},
    {{"strix::launch_hip_dense_rows", "fp32_store"}, bind_dense},
    {{"strix::q8_rows::launch_heads_f32", "heads.f32"}, bind_heads},
    {{"strix::ops::rope::launch", "bf16_round"}, bind_rope},
    {{"strix::attn_core::cache_rows::store_rows", "bf16"}, bind_store},
    {{"native", "copy"}, bind_native},
    {{"native", "clear"}, bind_native},
    {{"native", "upload"}, bind_native},
    {{"strix::engram::hip::enqueue_row_prep", "head_rms_bf16"}, bind_engram_prep},
    {{"strix::engram::hip::enqueue_inject", "normalized_bf16"}, bind_engram_inject},
    {{"strix::core::hc::enqueue_mixes", "f32_fn"}, bind_mixes},
    {{"strix::core::hc::enqueue_collapse", "f32"}, bind_collapse},
    {{"strix::core::hc::enqueue_expand", "f32"}, bind_expand},
    {{"strix::attn_core::group_pool::pool_groups_kernel", "q8_ape"}, bind_pool},
    {{"strix::attn_core::group_scan::score_kernel", "position_rows"}, bind_score},
    {{"strix::attn_core::group_select::enqueue_select", "position_rows"}, bind_select},
    {{"strix::attn_core::sparse::launch_flash_rows", "mla.list"}, bind_flash},
    {{"strix::attn_core::sparse::launch_flash_rows", "mla.window"}, bind_flash},
    {{"strix::ops::glu::launch_sigmoid_gate", "declared_exp.round_bf16"}, bind_sigmoid},
    {{"strix::ops::glu::launch_swiglu", "declared_exp.round_bf16"}, bind_swiglu},
    {{"strix::moe_core::enqueue_route_wave", "r1"}, bind_route},
    {{"strix::moe_q4k_a8::enqueue_probe", "c1"}, bind_gate_up},
    {{"strix::moe_q4k_a8::enqueue_down_rawdots", "c1.quantize_rawdots"}, bind_down},
    {{"strix::moe_core::enqueue_combine", "bf16_steps"}, bind_combine},
    {{"strix::enqueue_hip_greedy_rows", "index"}, bind_greedy},
};

}  // namespace

std::vector<HipStageBinder> hy4_stage_binders(const HipBindContext& context, const Hy4BindState& state) {
    const auto names = hy4_binder_launchers();
    if (names.size() != std::size(kEntries)) throw std::logic_error("hy4 spec binders: launcher table drift");
    std::vector<HipStageBinder> out;
    for (std::size_t i = 0; i < names.size(); ++i) {
        const auto& e = kEntries[i];
        if (e.name.symbol != names[i].symbol || e.name.mode != names[i].mode) throw std::logic_error("hy4 spec binders: launcher table drift");
        out.push_back({e.name.symbol, e.name.mode, [&context, &state, bind = e.bind](const LaunchBindingRequest& rq, const LoweredStage& stage) {
                           return bind(context, state, rq, stage);
                       }});
    }
    return out;
}

}  // namespace strix::exec
