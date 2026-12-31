#pragma once

#include <strix/env_flags.hpp>
#include <strix/moe/w2_pair_binding.hpp>
#include <strix/moe/w2_pair_reader.hpp>
#include <strix/models/nemochonk/nano_launch_defaults.hpp>
#include <string_view>
#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <strix/cuda/core/moe_w2_pair_sparse.cuh>
#endif

namespace strix::nemochonk::nano_w2_pair_sparse {

inline constexpr unsigned H = 4096, D = 768, E = 512, top_k = 10, moe_layers = 28;
using Binding = moe::W2PairBinding<H, D, E, moe_layers>;
using LayerView = Binding::LayerView;
inline constexpr auto blocks = Binding::blocks;
inline constexpr auto exponent_bytes = Binding::exponent_bytes;
inline constexpr auto code_bytes = Binding::code_bytes;
inline constexpr auto expert_bytes = Binding::expert_bytes;

[[nodiscard]] constexpr std::size_t memory_budget_bytes(unsigned layers = moe_layers,
                                                        unsigned experts = E) {
    return Binding::memory_budget_bytes(layers, experts);
}

[[nodiscard]] inline moe::W2PairPolicy policy() { return {envcfg::nano_w2_pair_sparse()}; }
[[nodiscard]] inline bool enabled() { return Binding::enabled(policy()); }

[[nodiscard]] inline moe::W2PairPlanes pack_layer_w2_pair_sparse(
    std::span<const std::uint8_t> b17, unsigned experts = E) {
    return Binding::pack_layer_w2_pair_sparse(policy(), b17, experts);
}

constexpr bool single_row(unsigned rows, unsigned routes) { return rows == 1 && routes == top_k; }

constexpr bool compact_decode(unsigned rows, unsigned routes, unsigned experts, unsigned latent) {
    return single_row(rows, routes) && experts == E && latent == D;
}

// Only the explicit wide mode can rotate a complete distinct CLI batch.
constexpr bool distinct_batch(bool wide, bool turbo, unsigned concurrency, std::size_t prompts) {
    return wide && turbo && concurrency >= 2 && concurrency <= nano_launch::dedup128_rows &&
           prompts == concurrency;
}

struct ReplacementRoute {
    unsigned concurrency, ep_world;
    bool one_shot, serving, tensor_parallel, speculative, soa;
    constexpr bool eligible() const {
        return concurrency == 1 && ep_world == 1 && one_shot && !serving &&
               !tensor_parallel && !speculative && !soa;
    }
};

static_assert(moe::W2PairReader::count * 17ULL == memory_budget_bytes(1));
static_assert(moe::W2PairReader::width == D && moe::W2PairReader::blocks == H / 32);

// The four-word dedup256 producer covers 160 routes, including verify2 at C=8.
inline constexpr unsigned wide_rows = 16;

constexpr unsigned wide_target_rows(ReplacementRoute route, bool exact, bool external,
                                    unsigned depth, bool internal_ready, bool copy15, bool q8) {
    const unsigned c = route.concurrency;
    if (exact || external || !c || c > nano_launch::dedup128_rows ||
        (c == 1 && !copy15) || (copy15 && c != 1)) return 0;
    if (route.speculative) {
        if (!internal_ready || !depth || depth > (c == 1 ? 5U : 1U)) return 0;
    } else if (depth || copy15) return 0;
    route.concurrency = 1;
    route.speculative = false;
    const unsigned rows = copy15 ? wide_rows : c * (depth ? 2U : 1U);
    return route.eligible() && (rows <= nano_launch::dedup128_rows || q8) ? rows : 0;
}

constexpr bool routed_slots(unsigned rows, unsigned slots, bool replaced, bool wide = false) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (rows == 2 && slots == 2 * top_k) return true;
#endif
    return single_row(rows, slots) ||
           (replaced && rows >= 2 && rows <= (wide ? wide_rows : nano_launch::dedup128_rows) && slots == rows * top_k);
}

constexpr bool verify_shape(unsigned rows, unsigned routes, unsigned experts, unsigned latent,
                            bool mtp, unsigned target_rows = 0) {
    const unsigned limit = target_rows ? target_rows : (mtp ? nano_launch::dedup128_rows : 1U);
    return rows >= 1 && limit <= wide_rows && rows <= limit &&
           compact_decode(1, routes, experts, latent);
}

template<class Tensor>
const std::uint8_t* down_source(const Tensor& down, bool narrow) {
    return narrow && !down.dev && down.pair_planes ? down.pair_planes->p : down.original_down();
}

struct MtpReplacementRoute {
    ReplacementRoute route;
    unsigned depth, draft_block;
    bool opt_in, internal, external, copy15, wave32, draft_ready;

    constexpr bool eligible() const {
        auto base = route;
        base.speculative = false;
        return opt_in && route.speculative && base.eligible() && internal && !external &&
               !copy15 && wave32 && depth >= 1 && depth <= 5 && draft_block == 40 && draft_ready;
    }

    static constexpr bool capacity(unsigned k, std::size_t rows, std::size_t slots,
                                   std::size_t ids, std::size_t masks) {
        if (k < 1 || k > 5 || rows <= k) return false;
        const unsigned needed = (k + 1) * top_k;
        if (k <= 3) return slots >= needed && ids >= needed && masks >= needed;
        return nano_launch::hip_single_dedup128(k + 1, top_k, E, true, rows, slots, ids, masks);
    }
};

inline std::string_view requested_mode() {
    const auto* raw = envcfg::lookup_unrecorded("STRIX_NANO_W2_PAIR_SPARSE");
    return raw ? std::string_view(raw) : std::string_view{};
}

inline bool wide_requested() {
    return requested_mode() == "1-wide" && enabled();
}

inline bool mtp_requested() {
    if (!enabled()) return false;
    const auto mode = requested_mode();
#if defined(__HIPCC__)
    if (mode.empty()) return true;
#endif
    return mode == "1" || mode == "1-mtp" || mode == "true" || mode == "on" || mode == "yes";
}

// The draft store has a single routed block at its checkpoint index.
template<class Draft>
bool draft_ready(const Draft& d) {
    if (!d.loaded || d.layer_idx != 40 || !compact_decode(1, d.cfg.top_k, d.cfg.experts, d.cfg.latent))
        return false;
    const auto& tensors = d.store.map;
    const auto up = tensors.find("blk.40.ffn_up_exps.weight");
    const auto down = tensors.find("blk.40.ffn_down_exps.weight");
    if (up == tensors.end() || down == tensors.end()) return false;
    const auto& u = up->second;
    const auto& w = down->second;
    if (!pair_down_shape(w, E) || !w.dev || w.dev->n != memory_budget_bytes(1) ||
        w.pair_planes || !u.info || u.dtype != w.dtype || !u.dev ||
        u.dev->n != memory_budget_bytes(1)) return false;
    const auto& dims = u.info->dims;
    return (dims.size() == 3 || (dims.size() == 4 && dims[3] == 1)) &&
           dims[0] == D && dims[1] == H && dims[2] == E;
}

template<class Runner>
bool admit_mtp(const Runner& r, ReplacementRoute route, unsigned k, bool external, bool exact) {
    if (exact || !mtp_requested() || !r.mtp_drafter) return false;
    const auto& d = *r.mtp_drafter;
    return MtpReplacementRoute{route, k, d.layer_idx, true, d.loaded, external,
                               envcfg::nano_copy15(), r.q8_fast_capable, draft_ready(d)}.eligible();
}

template<class Runner>
void check_mtp_graphs(const Runner& r) {
    if (r.mtp_ar_graph.captured) throw std::logic_error("MTP AR graph already captured");
    for (const auto& g : r.mtp_graphs)
        if (g.captured) throw std::logic_error("MTP graph already captured");
    for (const auto& row : r.mtp_copy_graphs)
        for (const auto& g : row)
            if (g.captured) throw std::logic_error("MTP copy graph already captured");
}

template<class Scratch>
bool wide_capacity(const Scratch& pf, unsigned rows) {
    const auto slots = std::size_t(rows) * top_k;
    return rows >= 2 && rows <= wide_rows && pf.cap >= rows &&
           pf.moe_ids && pf.moe_ids->n >= slots && pf.d_uniq_eid && pf.d_uniq_eid->n >= slots &&
           pf.d_uniq_mask && pf.d_uniq_mask->n >= slots * (rows > nano_launch::dedup128_rows ? 4U : 2U) &&
           pf.d_uniq_count && pf.d_uniq_count->n && pf.moe_act && pf.moe_act->n >= slots * H &&
           pf.moe_slots && pf.moe_slots->n >= slots * D;
}

// Called after synchronized prefill, before the first ownership change.
template<class Runner>
auto draft_for_rotation(Runner& r, unsigned k, bool copy15, bool q8) -> decltype(&r.store) {
    if (!r.mtp_drafter) return nullptr;
    auto& d = *r.mtp_drafter;
    const auto& pf = r.pf;
    const auto slots = std::size_t(k + 1) * top_k;
    if (copy15 || !draft_ready(d) ||
        !pf.moe_ids || !pf.d_uniq_eid || !pf.d_uniq_mask || !pf.moe_act || !pf.moe_slots ||
        !MtpReplacementRoute::capacity(k, pf.cap, pf.moe_ids->n, pf.d_uniq_eid->n, pf.d_uniq_mask->n) ||
        pf.moe_act->n < slots * H || pf.moe_slots->n < slots * D ||
        (q8 && k >= 4 && (!pf.hip_x16_tmp || pf.hip_x16_tmp->n * 2 < slots * H * 17 / 16)))
        throw std::logic_error("unsafe MTP W2 rotation");
    check_mtp_graphs(r);
    return &d.store;
}

template<class Runner>
void rotate(Runner& r, unsigned k, bool copy15, bool q8) {
    auto* draft = draft_for_rotation(r, k, copy15, q8);
    prepare_pair_down(r.store, E, r.stream, r.cfg.n_layers, draft);
}

// GGUF down consumes H activations and emits D latent values. The resident
// layout is [expert][D][H/32], unlike the prepacked single-expert view below.
#if defined(__HIPCC__) || defined(__CUDACC__)
template<class Stream, class Status>
inline bool try_launch_routed(const std::uint8_t* weights, unsigned experts,
                              const unsigned* ids, unsigned slots, const float* x, float* y,
                              Stream stream, Status& status, [[maybe_unused]] moe::W2PairMasks route = {}) {
    if (!weights || !experts || experts > E) return false;
    const auto* scales = weights + experts * code_bytes;
#if defined(__HIPCC__)
    const auto selected = policy();
    if (moe::w2_pair_detail::admits_pairs(slots) && envcfg::flag("STRIX_HIP_W2_PAIR_DEDUP", false) &&
        moe::try_launch_w2_pair_grouped(selected, weights, scales, x, y, H, D, ids, slots,
                                        experts, stream, status, route)) return true;
    return moe::try_launch_w2_pair_sparse<1, true>(selected, weights, scales, x, y, H, D, 0,
                                                   stream, status, 12, ids, slots);
#else
    return moe::cuda::try_launch_w2_pair_sparse<1, true>(policy(), weights, scales, x, y, H, D,
                                                         stream, status, 12, ids, slots);
#endif
}
#endif
#if defined(__HIPCC__)
// False allows fallback. After submission the caller must check status.
template<unsigned M>
inline bool try_launch(LayerView device, unsigned index, const float* x, float* y,
                       std::size_t available_lds, hipStream_t stream, hipError_t& status) {
    return Binding::try_launch<M>(policy(), device, index, x, y, available_lds, stream, status);
}
#endif

} // namespace strix::nemochonk::nano_w2_pair_sparse
