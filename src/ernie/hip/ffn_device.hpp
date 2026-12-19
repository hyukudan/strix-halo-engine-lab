#pragma once
// ERNIE 5.5 Flash Preview FFN branch on the device (model adapter; binds shared families only, no kernel bodies):
//   == the FFN branch of the host block (src/ernie/engine.cpp FirstRowReference::feed_forward) under the checkpoint
//   contract of the host chats (router-summed-scores, norm-routed-output, checkpoint-stores, soft-clip activation,
//   route scale 1 = multiply_fixed_gain off).
// Dense layer (no MoE): gate / up (FP8 rows, BF16 store), SiTU GLU (ops/glu softcapped_swiglu, BF16 store), down.
// MoE layer: fc1 latent projection (BF16 store); router planes (raw F32 logits, no store); the shared routing body
//   moe_core::enqueue_route_wave_split_summed on the device (the device form of moe::route_split_logits_ref: summed
//   sigmoid scores through numeric::declared_exp, bias ranks only, divisor max(sum, 1e-20), gain after; ids ascending per
//   row; no host read); the selected (row, expert) slots as ONE launch per projection kind over the shared row sweep
//   (core/dense_linear enqueue_slot_rows: w1 + w3 together, Format::mxfp4_b32, BF16 store), SiTU over all slots, w2
//   straight into the (row, slot) of the row's ascending-id order; the shared FP32-step combine (moe_core enqueue_combine<f32_steps_bf16>); latent RMS (ops/norm serial reference sum, the
//   host's order); fc2; shared expert (FP8 GLU on the branch input); y = bf16(fc2 + shared) (combine<bf16_steps, 1>).
// The constructor uploads every tensor of the layer (all 512 experts), so load time is separate from first token. No
// per-chat state: rows() can serve any number of chats. From ~64 rows per chunk the slots run expert-major: planned on the device
// (shared CSR planner, moe_core/expert_rows_plan.hpp) as tiles of 4 / 8 / 16 slots of one expert (core/dense_linear
// enqueue_expert_rows: the per-output row-sweep body of the slot path, so the same bits per slot; each expert matrix is decoded
// once per tile). FAST (the weights' decoded_tile lever) with at least 4 slots per expert on average (>= ~205 rows per chunk):
// the grouped WMMA tile of moe_core/grouped_row_image.hpp over the same row images (BF16 image of the latent rows, tiles of
// up to 256 rows of one expert; gate / up in plan order, SiTU per element, down scattered to the (row, slot) place of the sweep);
// its FP32 sums follow the tile's order, not the sweep's, so it is never taken in EXACT. A chunk is up to FfnScratch::rows()
// rows; the transient buffers belong to the owner's FfnScratch (one per rank, layers run one at a time). rows() only
// enqueues (no host read, no stream synchronise): the caller synchronises; fetch_route() copies the route of the last chunk to the host for the fixtures.
#include "ernie/hip/device_layer.hpp"
#include "ernie/hip/step_clock.hpp"

#include "core/dense_pair_rows_hip.hpp"
#include "exec/hip_decode_small_ops.hpp"
#include "ops/glu/softcapped_projection.hpp"
#include "core/fma_bf16_rows.hpp"
#include "moe_core/grouped_row_image.hpp"
#include "moe_core/grouped_row_iu4.hpp"
#include "moe_core/route_tap_hip.hpp"
#include "ernie/hip/ffn_geometry.hpp"
#include "moe_core/expert_rows_plan.hpp"
#include "moe_core/route_wave_kernel.hpp"
#include "moe_core/route_wave_split.hpp"
#include "moe_core/slot_owner_join.hpp"
#include "xport/tp_rows_join_hip.hpp"
#include "ops/glu/glu_device.hpp"
#include "ops/norm/rms_bf16_rows.hpp"
#include "strix/env_flags.hpp"
#include "strix/ernie/engine.hpp"
#include "strix/profiles/ernie.hpp"
#include "strix/model/bind.hpp"
#include "strix/moe/route_policy.hpp"
#include "strix/numeric/declared.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::ernie::device {

// The router exp: the declared arithmetic of the lab (the same bits on the host reference and the device).
struct RouteMath {
    STRIX_NUMERIC_HD static float exp(float x) { return numeric::declared_exp(x); }
};

// The checkpoint's router as a policy object (the reference shape binds the same fields: checked at construction).
inline constexpr moe::RoutePolicy kFfnRoute{
    .score = moe::RouteScore::sigmoid, .selection_bias = true, .key = moe::RouteKey::float_serial,
    .order = moe::RouteOrder::selection, .experts = kFfnExperts, .top_k = kFfnTopK, .n_group = 1U, .topk_group = 1U,
    .renormalize = true, .renorm_single = true, .renorm_eps = 1e-20F, .scale = 1.0F};

// Transient device buffers of FfnLayer::rows for up to rows() rows per chunk. One object serves every FfnLayer of an owner:
// the layers run one at a time on one stream and nothing in here survives a call (the route of the last chunk stays readable
// until the next call: FfnLayer::fetch_route). Each layer asks for the kinds it needs at construction; a kind is allocated
// once. Persistent per-layer data (weights, tables, router vectors) stays in the layer.
class FfnScratch {
public:
    explicit FfnScratch(unsigned max_rows) : rows_(max_rows) {
        if (max_rows == 0U) throw std::invalid_argument("ERNIE ffn: scratch rows");
    }
    FfnScratch(const FfnScratch&) = delete;
    FfnScratch& operator=(const FfnScratch&) = delete;
    ~FfnScratch() {
        for (const auto& o : owned_) (void)hipFree(o.first);
    }
    [[nodiscard]] unsigned rows() const { return rows_; }
    [[nodiscard]] std::size_t bytes() const {
        std::size_t total = 0;
        for (const auto& o : owned_) total += o.second;
        return total;
    }
    // MoE buffers: latent, router logits, route, plan, expert rows, combine, fc2, shared expert.
    void need_moe() {
        if (latent != nullptr) return;
        const auto before = bytes();
        const std::size_t R = rows_;
        latent = take<float>(R * kFfnLatent);
        logits_sel = take<float>(R * kFfnExperts);
        logits_mix = take<float>(R * kFfnExperts);
        eg = take<float>(R * kFfnTopK * kFfnExpertWidth);
        eu = take<float>(R * kFfnTopK * kFfnExpertWidth);
        ea = take<float>(R * kFfnTopK * kFfnExpertWidth);
        eo = take<float>(R * kFfnTopK * kFfnLatent);
        mixture = take<float>(R * kFfnLatent);
        normed = take<float>(R * kFfnLatent);
        up = take<float>(R * kFfnHidden);
        sg = take<float>(R * kFfnExpertWidth);
        su = take<float>(R * kFfnExpertWidth);
        sa = take<float>(R * kFfnExpertWidth);
        sd = take<float>(R * kFfnHidden);
        weights = take<float>(R * kFfnTopK);
        ids = take<std::uint32_t>(R * kFfnTopK);
        const auto words = moe_core::expert_rows::words<kFfnExperts, kFfnTopK>(rows_, kFfnTileMin);
        plan = take<unsigned>(words);
        if (bytes() - before != ffn_moe_bytes(rows_) + words * sizeof(unsigned))
            throw std::logic_error("ERNIE ffn: inconsistent MoE scratch layout");
    }
    // BF16 images of the latent rows and of the activated expert rows (grouped expert tile, FAST).
    void need_images() {
        if (latent_image != nullptr) return;
        latent_image = take<std::uint16_t>(std::size_t{rows_} * kFfnLatent);
        slot_image = take<std::uint16_t>(std::size_t{rows_} * kFfnTopK * kFfnExpertWidth);
    }
    // W4A4 routed prefill: the activation workspace, and the ONE codes scratch of the streamed expert image (gate, up and, with
    // `down`, down codes of the layer running; every layer encodes into it before its pass and at load writes its throwaway
    // requantiser codes there). A later layer that needs the down codes regrows it: layers read iu4_codes at pass time.
    void need_iu4(bool down) {
        if (iu4_image == nullptr)
            iu4_image = take<std::uint8_t>(moe_core::grouped_row_iu4::workspace_bytes(rows_ * kFfnTopK, kFfnExpertWidth));
        if (iu4_codes != nullptr && (iu4_down_ || !down)) return;
        release(iu4_codes);
        iu4_codes = take<std::uint8_t>(moe_core::grouped_row_iu4::stream_scratch(kFfnExperts, kFfnLatent, kFfnExpertWidth, down).bytes);
        iu4_down_ = down;
    }
    // Dense GLU rows [rows][width] (gate, up, activation); grows to the widest dense layer.
    void need_dense(unsigned width) {
        if (width <= dense_width_) return;
        for (float* p : {dense_g, dense_u, dense_a}) release(p);
        dense_g = take<float>(std::size_t{rows_} * width);
        dense_u = take<float>(std::size_t{rows_} * width);
        dense_a = take<float>(std::size_t{rows_} * width);
        dense_width_ = width;
    }

    float *latent = nullptr, *logits_sel = nullptr, *logits_mix = nullptr, *eg = nullptr, *eu = nullptr, *ea = nullptr,
          *eo = nullptr, *mixture = nullptr, *normed = nullptr, *up = nullptr, *sg = nullptr, *su = nullptr, *sa = nullptr,
          *sd = nullptr, *weights = nullptr, *dense_g = nullptr, *dense_u = nullptr, *dense_a = nullptr;
    std::uint32_t* ids = nullptr;
    unsigned* plan = nullptr;
    std::uint16_t *latent_image = nullptr, *slot_image = nullptr;
    std::uint8_t *iu4_image = nullptr, *iu4_codes = nullptr;

private:
    template <class T> T* take(std::size_t count) {
        void* p = nullptr;
        check(hipMalloc(&p, count * sizeof(T)), "ffn scratch");
        owned_.emplace_back(p, count * sizeof(T));
        return static_cast<T*>(p);
    }
    void release(void* p) {
        for (auto it = owned_.begin(); it != owned_.end(); ++it)
            if (it->first == p) {
                (void)hipFree(p);
                owned_.erase(it);
                return;
            }
    }
    unsigned rows_, dense_width_ = 0;
    bool iu4_down_ = false;
    std::vector<std::pair<void*, std::size_t>> owned_;
};

// Two-rank tensor-parallel share of an FFN (ERNIE pair TP decode; nullptr = the one-rank layer, unchanged). Routed experts
// kept by id [first, end) (pair::experts::Residency; the slots of the other experts run the zero stand-in at table index
// kExperts and are replaced by the peer's rows: moe_core/slot_owner_join.hpp); the shared / dense GLU by intermediate rows
// and fc2 / down by output rows (the owner's Weights row windows); halves joined by the shared row join. Bitwise the
// one-rank layer: every kept row is a row of the one-rank launch, the combine reads all slots in the one-rank order.
struct FfnTp {
    static constexpr unsigned kRows = 16U, kActMax = 16384U;  // rows per TP step; widest joined GLU activation
    xport::tp_rows_join::RowsJoin* join = nullptr;
    std::uint32_t first = 0, end = 0;          // kept expert ids
    std::uint32_t* local_ids = nullptr;        // [kRows * kFfnTopK]
    float *eo = nullptr, *act = nullptr;       // joined slot rows [kRows * kFfnTopK][kFfnLatent], activation [kRows][kActMax]
    float* standin = nullptr;                  // zero expert image (one per owner, every layer's table index kExperts)
};

// The W4A4 routed prefill of one layer (the model's a4 policy): gate / up, and down when the policy keeps it at A4.
struct FfnIu4 {
    bool gate_up = false, down = false;
};

class FfnLayer {
public:
    static constexpr unsigned kTopK = kFfnTopK, kExperts = kFfnExperts, kLatent = kFfnLatent, kHidden = kFfnHidden,
                              kExpertWidth = kFfnExpertWidth;

    // `scratch` (shared by the layers of the owner, which run one at a time) must outlive the layer; its rows() is the chunk size.
    using Iu4 = FfnIu4;
    FfnLayer(Weights& w, unsigned layer, FfnScratch& scratch, float route_scale = 1.0F, const FfnTp* tp = nullptr,
             Iu4 prefill_iu4 = {})
        : FfnLayer(w, target_layer_prefix(layer), layer_has_moe(layer), scratch, route_scale, tp, prefill_iu4) {
        layer_ = layer;
        if (prefill_iu4.gate_up)
            std::fprintf(stderr, "ernie routed prefill prepared on layer %u: %s\n", layer, moe_core::grouped_row_iu4::kIdentity);
    }
    // The same branch bound to the tensors under `prefix` ("model.layers.L." or the drafter's "model.mtp.I.").
    // tp: the two-rank tensor-parallel share (nullptr = one rank). prefill_iu4: the opt-in W4A4 routed prefill, one-rank
    // layers only.
    FfnLayer(Weights& w, const std::string& prefix, bool moe, FfnScratch& scratch, float route_scale = 1.0F,
             const FfnTp* tp = nullptr, Iu4 prefill_iu4 = {})
        : sc_(&scratch), tp_(tp), moe_(moe), grouped_experts_(w.grouped_experts() && tp == nullptr) {
        if (prefill_iu4.gate_up && tp != nullptr)
            throw std::invalid_argument("ernie ffn: the W4A4 routed prefill runs on one-rank layers only (not with --tp); drop STRIX_MOE_EXPERT_GEMM=w4a4 or use --layer-cut");
        const auto t0 = std::chrono::steady_clock::now();
        if (!moe_) {
            dense_ = Triple{&w.matrix(prefix + "mlp.gate_proj.weight"), &w.matrix(prefix + "mlp.up_proj.weight"),
                            &w.matrix(prefix + "mlp.down_proj.weight")};
            width_ = dense_.w1->view.outputs;
            sc_->need_dense(width_);
        } else {
            namespace names = data::weights::checkpoint::tensor_names;
            const auto p = std::string(prefix).append(names::moe_prefix);
            fc1_ = &w.matrix(p + "fc1_latent_proj.weight");
            fc2_ = &w.matrix(p + "fc2_latent_proj.weight");
            gate_sel_ = &w.matrix(p + "gate.weight");
            gate_mix_ = &w.matrix(p + "gate.weight_1");
            shared_ = {&w.matrix(p + "shared_experts.w1.weight"), &w.matrix(p + "shared_experts.w3.weight"),
                       &w.matrix(p + "shared_experts.w2.weight")};
            constexpr std::array projections{names::routed_gate, names::routed_up, names::routed_down};
            std::array<std::vector<const std::uint8_t*>, projections.size()> bases;
            for (auto& base : bases) base.reserve(kExperts);
            bool first_image = true;
            for (unsigned e = 0; e < kExperts; ++e) {
                if (tp_ && (e < tp_->first || e >= tp_->end)) {  // kept by the peer: never loaded here
                    for (auto& base : bases) base.push_back(nullptr);
                    continue;
                }
                const auto expert = std::string(p).append(names::experts_prefix) + std::to_string(e) + ".";
                for (std::size_t k = 0; k < projections.size(); ++k) {
                    const auto name = std::string(expert).append(projections[k]);
                    const auto& m = w.matrix(name);
                    if (k == 0U && first_image) {
                        first_image = false;
                        expert_format_ = m.format;
                        expert_row_bytes_ = m.view.row_bytes;
                        if (expert_format_ != wd::Format::mxfp4_b32 && expert_format_ != wd::Format::sp2_b32)
                            throw std::runtime_error("ERNIE ffn: unsupported routed expert image " + name);
                    }
                    if (m.format != expert_format_ || m.view.inputs != kExpertWidth || m.view.outputs != kLatent ||
                        m.view.row_bytes != expert_row_bytes_)
                        throw std::runtime_error("ERNIE ffn: incompatible routed expert image " + name);
                    bases[k].push_back(m.view.data);
                }
            }
            bias_ = w.host_values(p + "e_score_correction_bias");
            gain_ = w.host_values(p + "gate.routed_scaling_factor_param");
            if (bias_.size() != kExperts || gain_.size() != kExperts) throw std::runtime_error("ERNIE ffn: router vectors");
            bias_dev_ = static_cast<const float*>(upload(bias_.data(), kExperts * sizeof(float)));
            gain_dev_ = static_cast<const float*>(upload(gain_.data(), kExperts * sizeof(float)));
            if (tp_) {  // table index kExperts = the zero stand-in; the peer's experts point at it too (never stored)
                if (tp_->standin == nullptr || first_image) throw std::runtime_error("ERNIE ffn TP: stand-in / kept experts");
                for (auto& base : bases) {
                    for (auto& b : base)
                        if (b == nullptr) b = reinterpret_cast<const std::uint8_t*>(tp_->standin);
                    base.push_back(reinterpret_cast<const std::uint8_t*>(tp_->standin));
                }
            }
            for (std::size_t k = 0; k < bases.size(); ++k)
                table_[k] = static_cast<const std::uint8_t* const*>(upload(bases[k].data(), bases[k].size() * sizeof(bases[k][0])));
            const auto& norm = w.tensor(p + "latent_norm.weight");
            std::vector<std::uint8_t> raw(kLatent * 2U);
            if (norm.wire_dtype != "BF16" || norm.payload.range.bytes != raw.size())
                throw std::runtime_error("ERNIE ffn: latent_norm.weight is not BF16 [2048]");
            w.read_raw(norm, raw, p + "latent_norm.weight");
            latent_norm_ = static_cast<const std::uint16_t*>(w.allocate(raw.size()));
            check(hipMemcpy(const_cast<std::uint16_t*>(latent_norm_), raw.data(), raw.size(), hipMemcpyHostToDevice), "upload latent norm");
            policy_ = checkpoint_reference_shape().route;
            if (policy_.score != kFfnRoute.score || policy_.selection_bias != kFfnRoute.selection_bias ||
                policy_.key != kFfnRoute.key || policy_.order != kFfnRoute.order || policy_.experts != kFfnRoute.experts ||
                policy_.top_k != kFfnRoute.top_k || policy_.renormalize != kFfnRoute.renormalize ||
                policy_.math != kFfnRoute.math)
                throw std::runtime_error("ERNIE ffn: the checkpoint router is not the device router policy");
            policy_.scale = route_scale;
            sc_->need_moe();
            if (grouped_images()) sc_->need_images();
            if (prefill_iu4.gate_up) prepare_iu4(w, prefill_iu4.down, bases);
        }
        load_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    FfnLayer(const FfnLayer&) = delete;
    FfnLayer& operator=(const FfnLayer&) = delete;
    ~FfnLayer() {
        for (auto* p : uploads_) (void)hipFree(p);
    }

    // The layer's own device uploads (expert tables, router vectors); the scratch is the owner's (FfnScratch::bytes).
    [[nodiscard]] std::size_t device_bytes() const { return upload_bytes_; }
    [[nodiscard]] double load_seconds() const { return load_seconds_; }
    // Expert path selection for the next rows() calls: 0 = by chunk rows (default), 1 = the per-slot path, 4 / 8 / 16 = tiles of
    // that many slots per expert. Every choice stores the same bits.
    void set_expert_tile(unsigned tile) {
        if (tile != 0U && tile != 1U && tile != 4U && tile != 8U && tile != 16U) throw std::invalid_argument("ERNIE ffn: expert tile");
        expert_tile_ = tile;
    }
    // The route of the last rows() call: ids / weights in the host route order, [rows][10] (ids ascending after sorting).
    [[nodiscard]] const std::vector<std::uint32_t>& last_ids() const { return ids_; }
    [[nodiscard]] const std::vector<float>& last_weights() const { return route_weights_; }

    // Copies the route of the last chunk of the last rows() call (ids ascending per row, the weights of that order) to
    // last_ids() / last_weights() and synchronises `stream`. Not part of the step: the fixtures read the route here.
    hipError_t fetch_route(hipStream_t stream) {
        if (!moe_ || last_n_ == 0U) return hipSuccess;
        ids_.resize(std::size_t{last_n_} * kTopK);
        route_weights_.resize(ids_.size());
        if (auto st = hipMemcpyAsync(ids_.data(), sc_->ids, ids_.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream);
            st != hipSuccess) return st;
        if (auto st = hipMemcpyAsync(route_weights_.data(), sc_->weights, route_weights_.size() * sizeof(float),
                                     hipMemcpyDeviceToHost, stream); st != hipSuccess) return st;
        return hipStreamSynchronize(stream);
    }

    void set_clock(StepClock* clock) { clock_ = clock; }  // nullptr = no step marks

    hipError_t rows(const float* x, unsigned rows, float* out, hipStream_t stream) {
        return rows_observed(x, rows, out, stream, [](unsigned) { return hipSuccess; });
    }

    // The observer can consume the complete route before scratch is reused.
    template<class Observer>
    hipError_t rows_observed(const float* x, unsigned rows, float* out, hipStream_t stream, Observer observe) {
        try {
            // Chunk rows: the grouped expert tile takes the whole step (its rows per expert set its speed); the row sweep
            // keeps the 128-row chunks it is measured fastest at (8K EXACT: 2.6 ms per row over the rank's MoE layers at
            // 128 rows, 8.8 at 2048: its expert tiles loop over a capped grid). The sweep's per-row bits do not depend on
            // the chunk, so EXACT is unchanged by either size.
            const bool grouped = grouped_route(rows) != moe_core::grouped_row_iu4::Route::sweep;
            iu4_encoded_ = false;  // the shared codes scratch holds another layer's codes since this layer last ran
            const unsigned step = ffn_chunk_rows(sc_->rows(), tp_ != nullptr, grouped);
            for (unsigned first = 0; first < rows; first += step) {
                const unsigned n = std::min(step, rows - first);
                const auto status = chunk(x + std::size_t{first} * kHidden, n, out + std::size_t{first} * kHidden, stream);
                if (status != hipSuccess) return status;
                if (const auto seen = observe(n); seen != hipSuccess) return seen;
            }
        } catch (const std::exception&) {
            return hipErrorUnknown;
        }
        return hipSuccess;
    }

private:
    struct Triple {
        const Matrix *w1 = nullptr, *w3 = nullptr, *w2 = nullptr;
    };
    static constexpr unsigned kTileMin = kFfnTileMin, kGroupedCap = 256U;  // kGroupedCap: rows per grouped expert tile
    bool grouped_images() const { return grouped_experts_ && expert_format_ == wd::Format::mxfp4_b32; }
    moe_core::grouped_row_iu4::Route grouped_route(unsigned rows) const {
        return moe_core::grouped_row_iu4::select(iu4_gate_up_, grouped_images(), expert_tile_ != 0U,
                                                std::uint64_t{rows} * kTopK, kExperts);
    }

    // Load: the layer's resident step table per projection (one FP32 per output and 128 inputs per expert) under the policy's
    // weight rule, by the shared device requantiser; its codes land in the scratch region the per-pass encode reuses.
    void prepare_iu4(Weights& w, bool down, const std::array<std::vector<const std::uint8_t*>, 3>& bases) {
        namespace core_i4 = moe_core::grouped_row_iu4;
        namespace contract = moe_core::grouped_iu4a4;
        namespace a4 = lowprec::a4;
        if (expert_format_ != wd::Format::mxfp4_b32 || !core_i4::device_supported() ||
            !core_i4::supported(kLatent, kExpertWidth) || !core_i4::supported(kExpertWidth, kLatent))
            throw std::runtime_error("ERNIE grouped IU4 requires checkpoint MXFP4 experts and HIP IU4 WMMA");
        sc_->need_iu4(down);
        const auto layout = core_i4::stream_scratch(kExperts, kLatent, kExpertWidth, down);
        for (unsigned m = 0; m < (down ? 3U : 2U); ++m) {
            const bool is_down = m == 2U;
            const unsigned inputs = is_down ? kExpertWidth : kLatent, outputs = is_down ? kLatent : kExpertWidth;
            const auto cb = contract::image_code_bytes(inputs, outputs);
            const auto sf = contract::image_step_floats(inputs, outputs);
            auto* steps = static_cast<float*>(w.allocate(kExperts * sf * sizeof(float)));
            const auto rule = moe_core::grouped_iu4a4_csr::weight_rule(
                strix::ernie::prefill_iu4_weight_rule(is_down ? a4::Projection::down : a4::Projection::gate_up));
            check(core_i4::prepare_steps_mxfp4(sc_->iu4_codes + layout.offset[m], steps, bases[m], inputs, outputs, rule, nullptr),
                  "ERNIE grouped IU4 steps");
            iu4_[m] = {nullptr, steps, cb, sf, kExperts};
        }
        check(hipStreamSynchronize(nullptr), "ERNIE grouped IU4 steps ready");
        iu4_gate_up_ = true;
        iu4_down_ = down;
    }
    // The streamed image of projection m: the layer's resident steps and the shared scratch for its codes.
    moe_core::grouped_iu4a4::ExpertImage iu4_image(unsigned m) const {
        auto image = iu4_[m];
        image.codes = sc_->iu4_codes + moe_core::grouped_row_iu4::stream_scratch(kExperts, kLatent, kExpertWidth, true).offset[m];
        return image;
    }
    // FFN_EXPERT_TILE (fixtures) forces a tile (1 = slot path, 4 / 8 / 16); else the shared policy (expert_rows_plan.hpp).
    unsigned pick_tile(unsigned rows) const {
        if (expert_tile_ != 0U) return expert_tile_ == 1U ? 0U : expert_tile_;
        if (const auto tile = moe_core::expert_rows::verify_tile_rows(rows, kTopK); tile != 0U) return tile;
        return moe_core::expert_rows::tile_rows(std::uint64_t{rows} * kTopK, kExperts);
    }
    static float renorm_floor() { return model::nearest_float(data::moe::router_renorm_floor); }
    static constexpr float kEps = model::nearest_float(data::attention::rms_norm_eps);

    void* upload(const void* host, std::size_t bytes) {
        void* p = nullptr;
        check(hipMalloc(&p, bytes), "ffn table");
        uploads_.push_back(p);
        upload_bytes_ += bytes;
        check(hipMemcpy(p, host, bytes, hipMemcpyHostToDevice), "ffn table upload");
        return p;
    }

    using Activation = ops::glu::SoftcappedProjection<moe::declared_math::DeclaredGluMath>;
    static constexpr Activation kActivation{model::nearest_float(data::moe::activation_situ_beta),
                                            model::nearest_float(data::moe::activation_situ_linear_beta)};

    static hipError_t activate(const float* gate, const float* up, float* output, std::size_t n, hipStream_t stream) {
        ops::glu::launch_softcapped_swiglu<moe::declared_math::DeclaredGluMath, ops::glu::Round::bf16>(
            gate, up, n, kActivation.gate_cap, kActivation.up_cap, output, stream);
        return hipGetLastError();
    }

    // Gate / up projections, SiTU, down. The two dot stores and the activation retain their BF16 boundaries.
    hipError_t glu(const Triple& t, const float* in, unsigned n, float* g, float* u, float* a, float* out, hipStream_t s) {
        const auto& gate = *t.w1;
        const auto& up = *t.w3;
        const bool fuse = exec::hip_decode::fuse_small_ops(exec::hip_decode::small_ops_enabled(), n) &&
                          gate.format == up.format && gate.view.inputs == up.view.inputs &&
                          gate.view.outputs == up.view.outputs && gate.view.row_bytes == up.view.row_bytes;
        const auto status = exec::hip_decode::dispatch_small_ops(fuse,
            [&] { return dl::enqueue_pair_rows(gate.format, gate.view, up.view, in, a, kActivation, s); },
            [&] { return exec::hip_decode::submit_leaves(hipSuccess,
                [&] { return linear<true>(gate, in, g, n, s); },
                [&] { return linear<true>(up, in, u, n, s); },
                [&] { return activate(g, u, a, std::size_t{n} * gate.view.outputs, s); }); });
        if (status != hipSuccess) return status;
        return linear<true>(*t.w2, a, out, n, s);
    }

    // One grouped expert launch (gate + up when projections = 2, else down) over the plan of this chunk; BF16 stores.
    template <moe_core::grouped_row_image::Side Which>
    hipError_t grouped_experts(std::array<const std::uint8_t* const*, 2> table, std::array<float*, 2> out, const std::uint16_t* a16,
                               const moe_core::grouped_row_image::Plan& plan, unsigned inputs, unsigned outputs,
                               unsigned projections, unsigned n, unsigned slots, unsigned tile_bound, std::size_t row_bytes,
                               hipStream_t s) {
        moe_core::grouped_row_image::Args args{};
        for (unsigned p = 0; p < projections; ++p) {
            args.table[p] = table[p];
            args.out[p] = out[p];
        }
        args.a16 = a16;
        args.plan = plan;
        args.row_bytes = row_bytes;
        args.inputs = inputs;
        args.outputs = outputs;
        args.top_k = kTopK;
        args.projections = projections;
        args.cap = kGroupedCap;
        args.tile_bound = tile_bound;
        args.max_tile_rows = std::min(kGroupedCap, n);                     // an expert holds at most one slot per row
        args.mean_tile_rows = (slots + kExperts - 1U) / kExperts;
        args.round_bf16 = true;
        return moe_core::grouped_row_image::launch<Which>(args, s);
    }

    static hipError_t situ(const float* g, const float* u, std::size_t count, float* a, hipStream_t s) {
        ops::glu::launch_softcapped_swiglu<moe::declared_math::DeclaredGluMath, ops::glu::Round::bf16>(
            g, u, count, model::nearest_float(data::moe::activation_situ_beta),
            model::nearest_float(data::moe::activation_situ_linear_beta), a, s);
        return hipGetLastError();
    }

    hipError_t sweep_experts(unsigned slots, unsigned tile, unsigned tile_bound, dl::ExpertTiles tiles,
                             const std::uint32_t* ids, float* out, hipStream_t s) {
        FfnScratch& sc = *sc_;
        const dl::ExpertRows up{{table_[0], table_[1]}, {sc.eg, sc.eu}, kLatent, kExpertWidth, kTopK, kTopK, 2U,
                               expert_row_bytes_, tiles};
        if (auto st = dl::enqueue_routed_rows<true>(expert_format_, up, tile, tile_bound, slots, ids, sc.latent, s);
            st != hipSuccess) return st;
        if (auto st = activate(sc.eg, sc.eu, sc.ea, std::size_t{slots} * kExpertWidth, s); st != hipSuccess) return st;
        const dl::ExpertRows down{{table_[2], nullptr}, {out, nullptr}, kExpertWidth, kLatent, 1U, kTopK, 1U,
                                 expert_row_bytes_, tiles};
        return dl::enqueue_routed_rows<true>(expert_format_, down, tile, tile_bound, slots, ids, sc.ea, s);
    }

    // chunk() as this rank's share (FfnTp): the same steps and stores on this rank's halves, joined. Dense layer: GLU by
    // intermediate rows -> join -> down by output rows -> join. MoE: fc1 + router replicated; owned expert slots and
    // the shared GLU activation half in the same wire message; combine and latent norm replicated; fc2 + shared down by
    // output rows; sum; join.
    hipError_t chunk_tp(const float* x, unsigned n, float* out, hipStream_t s) {
        FfnScratch& sc = *sc_;
        auto& join = *tp_->join;
        if (n > sc.rows()) return hipErrorInvalidValue;
        if (!moe_) {
            step_begin(clock_, Step::ffn_post, s);
            const unsigned half = width_, outs = dense_.w2->view.outputs;
            if (std::size_t{half} * 2U > FfnTp::kActMax || dense_.w2->view.inputs != 2U * half) return hipErrorInvalidValue;
            if (auto st = linear<true>(*dense_.w1, x, sc.dense_g, n, s); st != hipSuccess) return st;
            if (auto st = linear<true>(*dense_.w3, x, sc.dense_u, n, s); st != hipSuccess) return st;
            if (auto st = situ(sc.dense_g, sc.dense_u, std::size_t{n} * half, join.begin(std::size_t{n} * half), s); st != hipSuccess)
                return st;
            join.expect_next(std::size_t{n} * outs);
            join.join_into(n, half, tp_->act, s);
            if (auto st = linear<true>(*dense_.w2, tp_->act, join.begin(std::size_t{n} * outs), n, s); st != hipSuccess) return st;
            join.join_into(n, outs, out, s);
            step_end(clock_, s);
            return hipGetLastError();
        }
        step_begin(clock_, Step::ffn_pre, s);
        if (auto st = linear<true>(*fc1_, x, sc.latent, n, s); st != hipSuccess) return st;
        if (auto st = linear<false>(*gate_sel_, x, sc.logits_sel, n, s); st != hipSuccess) return st;
        if (auto st = linear<false>(*gate_mix_, x, sc.logits_mix, n, s); st != hipSuccess) return st;
        if (auto st = moe_core::enqueue_route_wave_split_summed<kFfnRoute, RouteMath, true>(
                sc.logits_sel, sc.logits_mix, bias_dev_, gain_dev_, renorm_floor(), policy_.scale, sc.ids, sc.weights, n, s);
            st != hipSuccess) return st;
        last_n_ = n;
        const unsigned slots = n * kTopK;
        // Wide prefill tiles (n > kRows) reuse the weights and prune this rank's non-resident assignments from the shared
        // device CSR while preserving the original output slots; the slot path runs every slot, the peer's on the zero
        // stand-in. Decode and verify widths take the one-rank choice too (pick_tile: shared verify tiles, then the shared
        // tile policy; one row = slot path); STRIX_ERNIE_TP_DECODE_TILES=0 restores the slot path at those widths. EXACT
        // either way: owned slots keep their bits (expert_rows_plan.hpp), peer slots are +0 on both paths and the join
        // never reads them. The two-rank same-build identity and timing check is still owed
        // (docs/models/ernie-5.5-flash-preview/engine-bind.md).
        static const bool decode_tiles = env_flag_default_on("STRIX_ERNIE_TP_DECODE_TILES");
        const unsigned tile = n > FfnTp::kRows || decode_tiles ? pick_tile(n) : 0U;
        const unsigned tile_bound = moe_core::expert_rows::tile_capacity(n, kTopK, kExperts, tile);
        dl::ExpertTiles tiles{};
        const std::uint32_t* ids = tp_->local_ids;
        if (tile != 0U) {
            moe_core::expert_rows::Tables t{};
            const moe_core::expert_rows::OwnerRange owner{tp_->first, tp_->end};
            if (auto st = moe_core::expert_rows::enqueue<kExperts, kTopK>(sc.ids, n, sc.rows(), tile, kTileMin,
                                                                        sc.plan, t, s, owner); st != hipSuccess)
                return st;
            tiles = {t.offsets, t.experts, t.begins, t.rows, t.slots, t.tile_count};
            ids = sc.ids;
        } else if (auto st = moe_core::slot_owner::local_ids(sc.ids, tp_->local_ids, slots, tp_->first, tp_->end, kExperts, s);
                   st != hipSuccess) {
            return st;
        }
        step_end(clock_, s);
        step_begin(clock_, Step::experts, s);
        const unsigned shared_half = shared_.w1->view.outputs, outs = fc2_->view.outputs;
        if (std::size_t{shared_half} * 2U > FfnTp::kActMax || shared_.w2->view.inputs != 2U * shared_half ||
            shared_.w2->view.outputs != outs)
            return hipErrorInvalidValue;
        const std::size_t count = std::size_t{slots} * kLatent + std::size_t{n} * shared_half;
        float* mine = join.begin(count);
        const std::size_t activation_count = std::size_t{slots} * kExpertWidth;
        if (tile != 0U) {
            // The tiled projections leave holes for the peer's slots. Only owned outputs enter the combine, but the
            // activation pass and wire pack read the full planes, including the holes.
            if (auto st = hipMemsetAsync(sc.eg, 0, activation_count * sizeof(float), s); st != hipSuccess) return st;
            if (auto st = hipMemsetAsync(sc.eu, 0, activation_count * sizeof(float), s); st != hipSuccess) return st;
            if (auto st = hipMemsetAsync(mine, 0, std::size_t{slots} * kLatent * sizeof(float), s); st != hipSuccess)
                return st;
        }
        if (auto st = sweep_experts(slots, tile, tile_bound, tiles, ids, mine, s); st != hipSuccess) return st;
        step_end(clock_, s);
        step_begin(clock_, Step::ffn_post, s);
        if (auto st = linear<true>(*shared_.w1, x, sc.sg, n, s); st != hipSuccess) return st;
        if (auto st = linear<true>(*shared_.w3, x, sc.su, n, s); st != hipSuccess) return st;
        if (auto st = situ(sc.sg, sc.su, std::size_t{n} * shared_half, mine + std::size_t{slots} * kLatent, s); st != hipSuccess)
            return st;
        const unsigned rank = join.rank();
        const std::size_t shared_offset = std::size_t{slots} * kLatent;
        const auto join_slots = [&](const auto* wire) {
            return moe_core::slot_owner::join(sc.ids, wire + rank * count, wire + (1U - rank) * count, tp_->eo,
                                              slots, kLatent, tp_->first, tp_->end, s);
        };
        if (join.uses_int8_g256()) {
            join.expect_next(std::size_t{n} * outs);
            const auto* wire = join.swap_int8_g256(s);
            const auto w_words = pair::int8_g256_wire::wire_words(count);
            const auto groups = pair::int8_g256_wire::groups(count);
            if (auto st = moe_core::slot_owner::join_int8_g256(sc.ids, wire + rank * w_words, wire + (1U - rank) * w_words,
                                                               groups, tp_->eo, slots, kLatent, tp_->first, tp_->end, s);
                st != hipSuccess) return st;
            const xport::int8_g256_wire::PlaceArgs place{wire, w_words, groups, shared_offset, shared_half, shared_half, n,
                                                         tp_->act, 2U * shared_half};
            if (auto st = xport::int8_g256_wire::enqueue_place(place, s); st != hipSuccess) return st;
        } else if (join.uses_bf16()) {
            join.expect_next(std::size_t{n} * outs);
            const auto* wire = join.swap_bf16(s);
            if (auto st = join_slots(wire); st != hipSuccess) return st;
            const xport::bf16_wire::PlaceArgs place{wire, count, shared_offset, shared_half, shared_half, n,
                                                   tp_->act, 2U * shared_half};
            if (auto st = xport::bf16_wire::enqueue_place(place, s); st != hipSuccess) return st;
        } else {
            join.expect_next(std::size_t{n} * outs);
            const float* wire = join.swap(s);
            if (auto st = join_slots(wire); st != hipSuccess) return st;
            const std::size_t pitch = std::size_t{shared_half} * sizeof(float);
            for (unsigned k = 0; k < 2U; ++k)
                if (auto st = hipMemcpy2DAsync(tp_->act + std::size_t{k} * shared_half, 2U * pitch,
                                               wire + k * count + shared_offset, pitch, pitch, n,
                                               hipMemcpyDeviceToDevice, s); st != hipSuccess)
                    return st;
        }
        moe_core::enqueue_combine<moe::CombineForm::f32_steps_bf16, kTopK, kLatent>(sc.weights, tp_->eo, nullptr, sc.mixture, n, s);
        if (auto st = hipGetLastError(); st != hipSuccess) return st;
        const ops::norm::Bf16RmsRows norm{sc.mixture, latent_norm_, sc.normed, n, kLatent, kLatent, kLatent};
        if (auto st = ops::norm::enqueue_rms_bf16_rows<ops::norm::Bf16DeclaredSqrtTraits>(norm, kEps, ops::norm::RmsRowsReduction::parallel, s);
            st != hipSuccess) return st;
        if (auto st = linear<true>(*fc2_, sc.normed, sc.up, n, s); st != hipSuccess) return st;
        if (auto st = linear<true>(*shared_.w2, tp_->act, sc.sd, n, s); st != hipSuccess) return st;
        if (outs != kHidden / 2U) return hipErrorInvalidValue;
        moe_core::enqueue_combine<moe::CombineForm::bf16_steps, 1U, kHidden / 2U>(nullptr, sc.up, sc.sd,
                                                                                 join.begin(std::size_t{n} * outs), n, s);
        if (auto st = hipGetLastError(); st != hipSuccess) return st;
        join.join_into(n, outs, out, s);
        step_end(clock_, s);
        return hipGetLastError();
    }

    hipError_t chunk(const float* x, unsigned n, float* out, hipStream_t s) {
        if (tp_) return chunk_tp(x, n, out, s);
        FfnScratch& sc = *sc_;
        if (!moe_) {  // dense layer: the whole GLU is ffn_post
            step_begin(clock_, Step::ffn_post, s);
            const auto st = glu(dense_, x, n, sc.dense_g, sc.dense_u, sc.dense_a, out, s);
            step_end(clock_, s);
            return st;
        }
        step_begin(clock_, Step::ffn_pre, s);
        if (auto st = linear<true>(*fc1_, x, sc.latent, n, s); st != hipSuccess) return st;
        const bool fuse = exec::hip_decode::fuse_small_ops(exec::hip_decode::small_ops_enabled(), n);
        namespace hip_decode = exec::hip_decode;
        const auto& select = *gate_sel_;
        const auto& mix = *gate_mix_;
        const bool fuse_router = fuse && select.format == mix.format && select.view.inputs == mix.view.inputs &&
                                 select.view.outputs == mix.view.outputs && select.view.row_bytes == mix.view.row_bytes;
        const auto route = hip_decode::dispatch_small_ops(fuse_router, [&] {
            return hip_decode::submit_leaves(hipSuccess,
                [&] { return dl::enqueue_pair_rows(select.format, select.view, mix.view, x, sc.logits_sel,
                                                   moe_core::SplitSummedScoreStore<RouteMath>{}, s); },
                [&] { return moe_core::enqueue_route_wave_summed_scores<kFfnRoute, RouteMath, true>(
                    sc.logits_sel, bias_dev_, gain_dev_, renorm_floor(), policy_.scale, sc.ids, sc.weights, s); });
        }, [&] {
            return hip_decode::submit_leaves(hipSuccess,
                [&] { return linear<false>(select, x, sc.logits_sel, n, s); },
                [&] { return linear<false>(mix, x, sc.logits_mix, n, s); },
                [&] { return moe_core::enqueue_route_wave_split_summed<kFfnRoute, RouteMath, true>(
                    sc.logits_sel, sc.logits_mix, bias_dev_, gain_dev_, renorm_floor(), policy_.scale, sc.ids, sc.weights, n, s); });
        });
        if (route != hipSuccess) return route;
        if (layer_ && moe_core::route_tap_active()) {
            // Emit the same route record boundaries on the sweep and the grouped arm.
            for (unsigned first = 0; first < n; first += kFfnSweepRows) {
                const auto at = std::size_t{first} * kTopK;
                moe_core::route_tap(*layer_, std::min(kFfnSweepRows, n - first), kTopK, kExperts, sc.ids + at, sc.weights + at, s);
            }
        }
        last_n_ = n;
        // Experts: one launch per projection kind over the n * 10 (row, expert) slots; slot = row * 10 + rank.
        const unsigned slots = n * kTopK;
        const auto row_bytes = expert_row_bytes_;
        // FAST (decoded_tile lever) with enough rows per expert: the grouped WMMA tile over the same row images; tiles of up to
        // kGroupedCap rows of one expert. A forced FFN_EXPERT_TILE keeps the sweep.
        namespace gi4 = moe_core::grouped_row_iu4;
        const auto expert_route = grouped_route(n);
        const bool grouped = expert_route != gi4::Route::sweep;
        const bool active_iu4 = expert_route == gi4::Route::iu4;
        const unsigned tile = grouped ? kGroupedCap : pick_tile(n);
        dl::ExpertTiles tiles{};
        moe_core::grouped_row_image::Plan gplan{};
        unsigned tile_bound = 0U;
        if (tile != 0U) {  // expert-major plan on the device: tiles of `tile` slots of one expert (shared CSR planner)
            moe_core::expert_rows::Tables t{};
            if (auto st = moe_core::expert_rows::enqueue<kExperts, kTopK>(sc.ids, n, sc.rows(), tile, kTileMin, sc.plan, t, s);
                st != hipSuccess) return st;
            tiles = {t.offsets, t.experts, t.begins, t.rows, t.slots, t.tile_count};
            gplan = {t.offsets, t.experts, t.begins, t.rows, t.slots, t.tile_count};
            tile_bound = moe_core::expert_rows::tile_capacity(n, kTopK, kExperts, tile);
        }
        step_end(clock_, s);  // ffn_pre: fc1, router, route, plan
        step_begin(clock_, Step::experts, s);
        const bool fuse_slot_activation = fuse && !grouped && tile == 0U;
        const unsigned max_tile_rows = std::min(kGroupedCap, n);
        if (active_iu4) {
            static const bool witness = [] {
                std::fprintf(stderr, "ernie routed prefill active: %s\n", gi4::kIdentity);
                return true;
            }();
            (void)witness;
            if (!iu4_encoded_) {  // the layer's codes into the shared scratch at the resident steps (once per rows() call)
                for (unsigned m = 0; m < (iu4_down_ ? 3U : 2U); ++m) {
                    const auto image = iu4_image(m);
                    if (auto st = gi4::stream_codes_mxfp4(image.codes, image.steps, table_[m], kExperts, m == 2U ? kExpertWidth : kLatent,
                                                          m == 2U ? kLatent : kExpertWidth, s); st != hipSuccess) return st;
                }
                iu4_encoded_ = true;
            }
            const std::array<gi4::Projection, 2> projections{{{iu4_image(0), sc.eg}, {iu4_image(1), sc.eu}}};
            if (auto st = gi4::launch<gi4::Side::gather>(sc.latent, n, kLatent, kExpertWidth, gplan, kTopK,
                    kGroupedCap, tile_bound, max_tile_rows, projections, sc.iu4_image, s); st != hipSuccess)
                return st;
        } else if (fuse_slot_activation) {
            const dl::SlotRows up{{table_[0], table_[1]}, {nullptr, nullptr}, kLatent, kExpertWidth, kTopK, row_bytes};
            if (auto st = dl::enqueue_slot_gate_up(expert_format_, up, slots, sc.ids, sc.latent, sc.ea, kActivation, s);
                st != hipSuccess) return st;
        } else if (grouped) {
            // gate / up on the BF16 image of the latent rows (exact: the latent is stored BF16-rounded); rows land in plan order
            if (auto st = core::fma_rows::enqueue_bf16_operand_image(sc.latent, kLatent, n, sc.latent_image, s); st != hipSuccess)
                return st;
            if (auto st = grouped_experts<moe_core::grouped_row_image::Side::gather>(
                    {table_[0], table_[1]}, {sc.eg, sc.eu}, sc.latent_image, gplan, kLatent, kExpertWidth, 2U, n, slots, tile_bound, row_bytes, s);
                st != hipSuccess) return st;
        } else {
            if (auto st = sweep_experts(slots, tile, tile_bound, tiles, sc.ids, sc.eo, s); st != hipSuccess) return st;
        }
        if (grouped) {
            if (auto st = activate(sc.eg, sc.eu, sc.ea, std::size_t{slots} * kExpertWidth, s); st != hipSuccess)
                return st;
        }
        if (active_iu4 && iu4_down_) {
            const std::array<gi4::Projection, 1> projection{{{iu4_image(2), sc.eo}}};
            if (auto st = gi4::launch<gi4::Side::scatter>(sc.ea, slots, kExpertWidth, kLatent, gplan, kTopK,
                    kGroupedCap, tile_bound, max_tile_rows, projection, sc.iu4_image, s); st != hipSuccess)
                return st;
        } else if (grouped) {
            // down on the image of the activated rows (plan order); rows land at their flat slot, as the sweep stores them
            if (auto st = core::fma_rows::enqueue_bf16_operand_image(sc.ea, kExpertWidth, slots, sc.slot_image, s); st != hipSuccess)
                return st;
            if (auto st = grouped_experts<moe_core::grouped_row_image::Side::scatter>(
                    {table_[2], nullptr}, {sc.eo, nullptr}, sc.slot_image, gplan, kExpertWidth, kLatent, 1U, n, slots, tile_bound, row_bytes, s);
                st != hipSuccess) return st;
        } else if (fuse_slot_activation) {
            const dl::ExpertRows down{{table_[2], nullptr}, {sc.eo, nullptr}, kExpertWidth, kLatent, 1U, kTopK, 1U, row_bytes, {}};
            if (auto st = dl::enqueue_routed_rows<true>(expert_format_, down, 0U, 0U, slots, sc.ids, sc.ea, s);
                st != hipSuccess) return st;
        }
        step_end(clock_, s);  // experts: gate/up, SiTU, down
        step_begin(clock_, Step::ffn_post, s);
        moe_core::enqueue_combine<moe::CombineForm::f32_steps_bf16, kTopK, kLatent>(sc.weights, sc.eo, nullptr, sc.mixture, n, s);
        if (auto st = hipGetLastError(); st != hipSuccess) return st;
        const ops::norm::Bf16RmsRows norm{sc.mixture, latent_norm_, sc.normed, n, kLatent, kLatent, kLatent};
        if (auto st = ops::norm::enqueue_rms_bf16_rows<ops::norm::Bf16DeclaredSqrtTraits>(norm, kEps, ops::norm::RmsRowsReduction::parallel, s);
            st != hipSuccess) return st;
        if (auto st = linear<true>(*fc2_, sc.normed, sc.up, n, s); st != hipSuccess) return st;
        if (auto st = glu(shared_, x, n, sc.sg, sc.su, sc.sa, sc.sd, s); st != hipSuccess) return st;
        moe_core::enqueue_combine<moe::CombineForm::bf16_steps, 1U, kHidden>(nullptr, sc.up, sc.sd, out, n, s);
        step_end(clock_, s);
        return hipGetLastError();
    }

    std::optional<unsigned> layer_;
    std::array<moe_core::grouped_iu4a4::ExpertImage, 3> iu4_{};  // resident steps per projection (codes: the shared scratch, per pass)
    bool iu4_gate_up_ = false, iu4_down_ = false, iu4_encoded_ = false;
    FfnScratch* sc_;
    const FfnTp* tp_ = nullptr;  // two-rank share (nullptr = the one-rank layer)
    StepClock* clock_ = nullptr;
    bool moe_, grouped_experts_;
    double load_seconds_ = 0.0;
    Triple dense_{}, shared_{};
    wd::Format expert_format_ = wd::Format::mxfp4_b32;
    std::size_t expert_row_bytes_ = 0;
    const Matrix *fc1_ = nullptr, *fc2_ = nullptr, *gate_sel_ = nullptr, *gate_mix_ = nullptr;
    const std::uint16_t* latent_norm_ = nullptr;
    std::vector<float> bias_, gain_, route_weights_;
    std::vector<std::uint32_t> ids_;
    moe::RoutePolicy policy_{};
    unsigned width_ = 0, last_n_ = 0, expert_tile_ = 0U;
    const float *bias_dev_ = nullptr, *gain_dev_ = nullptr;
    const std::uint8_t* const* table_[3]{};
    std::vector<void*> uploads_;
    std::size_t upload_bytes_ = 0;
};
}  // namespace strix::ernie::device
