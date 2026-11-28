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

#include "core/dense_linear.hpp"
#include "core/fma_bf16_rows.hpp"
#include "moe_core/grouped_row_image.hpp"
#include "moe_core/expert_rows_plan.hpp"
#include "moe_core/route_wave_kernel.hpp"
#include "moe_core/route_wave_split.hpp"
#include "ops/glu/glu_device.hpp"
#include "ops/norm/rms_bf16_rows.hpp"
#include "strix/ernie/engine.hpp"
#include "strix/model/bind.hpp"
#include "strix/moe/route_policy.hpp"
#include "strix/numeric/declared.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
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
    .order = moe::RouteOrder::selection, .experts = 512U, .top_k = 10U, .n_group = 1U, .topk_group = 1U,
    .renormalize = true, .renorm_single = true, .renorm_eps = 1e-20F, .scale = 1.0F};

// Shape of the MoE branch (the checkpoint's: 512 experts, top-10, 2048-wide latent and experts, 4096 hidden).
inline constexpr unsigned kFfnTopK = 10U, kFfnExperts = 512U, kFfnLatent = 2048U, kFfnHidden = 4096U, kFfnExpertWidth = 2048U;
inline constexpr unsigned kFfnTileMin = 4U;  // smallest expert tile of the planner (sizes the plan tables)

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
        plan = take<unsigned>(moe_core::expert_rows::words<kFfnExperts, kFfnTopK>(rows_, kFfnTileMin));
    }
    // BF16 images of the latent rows and of the activated expert rows (grouped expert tile, FAST).
    void need_images() {
        if (latent_image != nullptr) return;
        latent_image = take<std::uint16_t>(std::size_t{rows_} * kFfnLatent);
        slot_image = take<std::uint16_t>(std::size_t{rows_} * kFfnTopK * kFfnExpertWidth);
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
    std::vector<std::pair<void*, std::size_t>> owned_;
};

class FfnLayer {
public:
    static constexpr unsigned kTopK = kFfnTopK, kExperts = kFfnExperts, kLatent = kFfnLatent, kHidden = kFfnHidden,
                              kExpertWidth = kFfnExpertWidth;

    // `scratch` (shared by the layers of the owner, which run one at a time) must outlive the layer; its rows() is the chunk size.
    FfnLayer(Weights& w, unsigned layer, FfnScratch& scratch, float route_scale = 1.0F)
        : FfnLayer(w, target_layer_prefix(layer), layer_has_moe(layer), scratch, route_scale) {}
    // The same branch bound to the tensors under `prefix` ("model.layers.L." or the drafter's "model.mtp.I.").
    FfnLayer(Weights& w, const std::string& prefix, bool moe, FfnScratch& scratch, float route_scale = 1.0F)
        : sc_(&scratch), moe_(moe), fast_tile_(w.decoded_tile()) {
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
            for (unsigned e = 0; e < kExperts; ++e) {
                const auto expert = std::string(p).append(names::experts_prefix) + std::to_string(e) + ".";
                for (std::size_t k = 0; k < projections.size(); ++k) {
                    const auto name = std::string(expert).append(projections[k]);
                    const auto& m = w.matrix(name);
                    if (k == 0U && e == 0U) {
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
        try {
            // Chunk rows: the grouped expert tile takes the whole step (its rows per expert set its speed); the row sweep
            // keeps the 128-row chunks it is measured fastest at (8K EXACT: 2.6 ms per row over the rank's MoE layers at
            // 128 rows, 8.8 at 2048: its expert tiles loop over a capped grid). The sweep's per-row bits do not depend on
            // the chunk, so EXACT is unchanged by either size.
            const bool grouped = grouped_images() && expert_tile_ == 0U &&
                                 moe_core::grouped_row_image::use_grouped_tile(true, std::uint64_t{rows} * kTopK, kExperts);
            const unsigned step = grouped ? sc_->rows() : std::min(sc_->rows(), kSweepChunk);
            for (unsigned first = 0; first < rows; first += step) {
                const unsigned n = std::min(step, rows - first);
                const auto status = chunk(x + std::size_t{first} * kHidden, n, out + std::size_t{first} * kHidden, stream);
                if (status != hipSuccess) return status;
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
    static constexpr unsigned kSweepChunk = 128U;                           // rows per chunk of the row-sweep expert path
    bool grouped_images() const { return fast_tile_ && expert_format_ == wd::Format::mxfp4_b32; }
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

    // gate / up projections, SiTU, down: the host `glu` lambda (every projection stored BF16, activation stored BF16).
    hipError_t glu(const Triple& t, const float* in, unsigned n, float* g, float* u, float* a, float* out, hipStream_t s) {
        const std::size_t width = t.w1->view.outputs;
        if (auto st = linear<true>(*t.w1, in, g, n, s); st != hipSuccess) return st;
        if (auto st = linear<true>(*t.w3, in, u, n, s); st != hipSuccess) return st;
        ops::glu::launch_softcapped_swiglu<moe::declared_math::DeclaredGluMath, ops::glu::Round::bf16>(
            g, u, std::size_t{n} * width, model::nearest_float(data::moe::activation_situ_beta),
            model::nearest_float(data::moe::activation_situ_linear_beta), a, s);
        if (auto st = hipGetLastError(); st != hipSuccess) return st;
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

    hipError_t chunk(const float* x, unsigned n, float* out, hipStream_t s) {
        FfnScratch& sc = *sc_;
        if (!moe_) {  // dense layer: the whole GLU is ffn_post
            step_begin(clock_, Step::ffn_post, s);
            const auto st = glu(dense_, x, n, sc.dense_g, sc.dense_u, sc.dense_a, out, s);
            step_end(clock_, s);
            return st;
        }
        step_begin(clock_, Step::ffn_pre, s);
        if (auto st = linear<true>(*fc1_, x, sc.latent, n, s); st != hipSuccess) return st;
        if (auto st = linear<false>(*gate_sel_, x, sc.logits_sel, n, s); st != hipSuccess) return st;
        if (auto st = linear<false>(*gate_mix_, x, sc.logits_mix, n, s); st != hipSuccess) return st;
        // Route on the device: ids ascending per row, weights of that order (the host route's bits).
        if (auto st = moe_core::enqueue_route_wave_split_summed<kFfnRoute, RouteMath, true>(
                sc.logits_sel, sc.logits_mix, bias_dev_, gain_dev_, renorm_floor(), policy_.scale, sc.ids, sc.weights, n, s);
            st != hipSuccess) return st;
        last_n_ = n;
        // Experts: one launch per projection kind over the n * 10 (row, expert) slots; slot = row * 10 + rank.
        const unsigned slots = n * kTopK;
        const auto row_bytes = expert_row_bytes_;
        // FAST (decoded_tile lever) with enough rows per expert: the grouped WMMA tile over the same row images; tiles of up to
        // kGroupedCap rows of one expert. A forced FFN_EXPERT_TILE keeps the sweep.
        const bool grouped = grouped_images() && expert_tile_ == 0U &&
                             moe_core::grouped_row_image::use_grouped_tile(true, slots, kExperts);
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
        if (grouped) {
            // gate / up on the BF16 image of the latent rows (exact: the latent is stored BF16-rounded); rows land in plan order
            if (auto st = core::fma_rows::enqueue_bf16_operand_image(sc.latent, kLatent, n, sc.latent_image, s); st != hipSuccess)
                return st;
            if (auto st = grouped_experts<moe_core::grouped_row_image::Side::gather>(
                    {table_[0], table_[1]}, {sc.eg, sc.eu}, sc.latent_image, gplan, kLatent, kExpertWidth, 2U, n, slots, tile_bound, row_bytes, s);
                st != hipSuccess) return st;
        } else {
            const dl::ExpertRows up{{table_[0], table_[1]}, {sc.eg, sc.eu}, kLatent, kExpertWidth, kTopK, kTopK, 2U, row_bytes, tiles};
            if (auto st = dl::enqueue_routed_rows<true>(expert_format_, up, tile, tile_bound, slots, sc.ids, sc.latent, s);
                st != hipSuccess)
                return st;
        }
        ops::glu::launch_softcapped_swiglu<moe::declared_math::DeclaredGluMath, ops::glu::Round::bf16>(
            sc.eg, sc.eu, std::size_t{slots} * kExpertWidth, model::nearest_float(data::moe::activation_situ_beta),
            model::nearest_float(data::moe::activation_situ_linear_beta), sc.ea, s);
        if (auto st = hipGetLastError(); st != hipSuccess) return st;
        if (grouped) {
            // down on the image of the activated rows (plan order); rows land at their flat slot, as the sweep stores them
            if (auto st = core::fma_rows::enqueue_bf16_operand_image(sc.ea, kExpertWidth, slots, sc.slot_image, s); st != hipSuccess)
                return st;
            if (auto st = grouped_experts<moe_core::grouped_row_image::Side::scatter>(
                    {table_[2], nullptr}, {sc.eo, nullptr}, sc.slot_image, gplan, kExpertWidth, kLatent, 1U, n, slots, tile_bound, row_bytes, s);
                st != hipSuccess) return st;
        } else {
            const dl::ExpertRows down{{table_[2], nullptr}, {sc.eo, nullptr}, kExpertWidth, kLatent, 1U, kTopK, 1U, row_bytes, tiles};
            if (auto st = dl::enqueue_routed_rows<true>(expert_format_, down, tile, tile_bound, slots, sc.ids, sc.ea, s);
                st != hipSuccess)
                return st;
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

    FfnScratch* sc_;
    StepClock* clock_ = nullptr;
    bool moe_, fast_tile_;  // fast_tile_: the decoded_tile lever of the weights (FAST / TURBO; never set in EXACT)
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
