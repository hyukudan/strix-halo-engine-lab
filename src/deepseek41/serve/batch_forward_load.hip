#include "strix/tier/draft_admission.hpp"
#include "batch_forward_impl.hpp"
#include "strix/ds41_k2_slim.hpp"
#include "strix/deepseek41_pair_defaults.hpp"
#include "strix/deepseek41_prefill.hpp"
#include "xport/decode_eager.hpp"
#include "strix/profile/decline.hpp"
#include "strix/weight/hybrid_rot_lut_overlay.hpp"
#include "hip/core/hw_queue_probe.hpp"
#include <iostream>

namespace strix::deepseek41 {
namespace {

// Byte ranges of the model file into device memory through the shared weight-load queue (core/weight_load_queue.hpp):
// O_DIRECT reads on bounded workers, per-ticket pinned staging retired by upload events, an own non-blocking copy
// stream. load() only queues; ready() is the one wait, at the end of the load or before the first consumer.
struct DirectLoader : strix::core::HipRangeWeightLoader {
    explicit DirectLoader(const std::filesystem::path& path) : HipRangeWeightLoader(path.string()) {
        strix::LoaderCapture::record(path, fd());
    }
};

// STRIX_DS41_TRELLIS_PREFILL=1 (strix/ds41_prefill_trellis.hpp; default off, draft): the tensors whose Q8_0 copy this
// rank never loads, because every reader (the batch steps and the bound device prefill) runs their trellis site. The
// load, the residency ledger, the host sizing (file_form_weight_sizes) and the prefill's binding take this one set; the
// load checks after preparing the sites that each of them has its sites. Off (or no trellis pack): empty.
std::set<std::string> trellis_replaced_names(const Plan& plan, const BatchForwardOptions& options) {
    std::set<std::string> out;
    if (!ds41::trellis_prefill_enabled() || ds41::trellis_env_spec().empty()) return out;
    const auto env = [](const char* name) {
        const char* v = ::strix::envcfg::lookup_unrecorded(name);
        return std::string(v != nullptr ? v : "");
    };
    ds41::TrellisReplaceRule rule;
    rule.binding = true;
    rule.dense_full = ds41::trellis_dense_full_enabled();
    rule.shexp_tp = env("STRIX_DS41_SHEXP_TP") == "1";
    rule.all_attention = !(options.world == 2U && options.tp_attention);
    rule.hybrid_head = strix::weight::hybrid_rot_lut::process_request().on();  // hybrid binding decides whether GGUF is needed
    rule.overlay = !options.weights_overlay.empty() || !env("STRIX_DS41_OVERLAY").empty();  // as the load: any path
    const auto classes = ds41::parse_trellis_site_classes(env("STRIX_DS41_TRELLIS_SITES"));
    const auto enabled = [&](const std::string& name) { return ds41::trellis_class_enabled(classes, name); };
    for (const auto& s : plan.steps)
        for (const auto& w : s.weights)
            if (ds41::trellis_replaces_q8(w, rule, enabled)) out.insert(w);
    return out;
}

bool batch_expert_tp(const BatchForwardOptions& options, std::uint32_t inter) {
    bool streamed = false;
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    streamed = !options.native_experts.empty();
#endif
    return ds41::expert_tp::decode_enabled(options.world, inter, streamed);
}

// STRIX_DS41_K2_EXPERTS=1 (lever decode_k2_experts, default off) with STRIX_DS41_K2_PACK: the trellis pack whose routed
// experts replace every layer's _exps.weight banks, or empty. One node holds every expert; two ranks are expert parallel
// (rank r the whole experts of plan::uniform_rank_range, 192 + 192 at DS41, combined by the half-sum exchange as the
// incumbent EP2 banks), so the intermediate-split expert TP (STRIX_DS41_EXPERT_TP) is refused. The load, the residency
// ledger, the host sizing and the prefill's binding read this one switch.
std::filesystem::path k2_pack_for(const BatchForwardOptions& options) {
    auto pack = ds41::k2::pack_from_env();
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    if (!options.native_experts.empty() && ((options.world != 1 && options.world != 2) || options.first_layer || options.layers != 40 ||
        !pack.empty() || strix::weight::hybrid_rot_lut::process_request().on()))
        throw std::invalid_argument("native b17 requires single or EP2, all layers and no other expert pack");
    if (!options.native_experts.empty() && options.world == 2 && batch_expert_tp(options, ds41::expert_tp::inter))
        throw std::invalid_argument("native b17 requires whole experts; disable STRIX_DS41_EXPERT_TP");
#endif
    if (!pack.empty() && options.world != 1U && options.world != 2U)
        throw std::invalid_argument("deepseek41 batch forward: STRIX_DS41_K2_EXPERTS binds one node or two expert-parallel ranks");
    if (!pack.empty() && options.world == 2U && ds41::expert_tp::decode_enabled(options.world, ds41::expert_tp::inter, false))
        throw std::invalid_argument("deepseek41 batch forward: STRIX_DS41_K2_EXPERTS on two ranks is expert parallel (whole experts "
                                    "per rank); set STRIX_DS41_EXPERT_TP=0");
    if (!pack.empty() && strix::weight::hybrid_rot_lut::process_request().on())
        throw std::invalid_argument("deepseek41 batch forward: STRIX_DS41_K2_EXPERTS does not combine with a hybrid rot-lut overlay");
    return pack;
}
bool k2_skips(const std::filesystem::path& pack, const std::string& name) { return !pack.empty() && name.ends_with("_exps.weight"); }
ds41::k2::Geometry k2_geometry(const TargetModel& model) { return ds41::k2::target_geometry(model.config); }
// A slim target's routed banks: the rot-lut overlay (slim_probe) or the K2 pack (STRIX_DS41_K2_EXPERTS), never both
// (k2_pack_for refuses the overlay).
TargetModel validate_for_batch(const std::filesystem::path& gguf, const BatchForwardOptions& options) {
    namespace hy = strix::weight::hybrid_rot_lut;
    const hy::Overlay slim_probe = hy::process_request().on()
        ? hy::Overlay::probe(ds41::hybrid_rot_lut::kRoutedFamily, hy::process_request()) : hy::Overlay{};
    const auto pack = k2_pack_for(options);
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    if (!options.native_experts.empty())
        return validate_batch_target(read_file(gguf), slim_probe, [&](const Config& c) {
            if (c.num_hidden_layers != 40 || c.n_routed_experts != 384 || c.num_experts_per_tok != 6 ||
                c.hidden_size != 5120 || c.moe_intermediate_size != 2304)
                throw std::invalid_argument("native slim geometry");
            return HipTierSite::slim_identity(options.native_experts);
        });
#endif
    return validate_batch_target(read_file(gguf), slim_probe, ds41::k2::slim_binder(pack));
}

std::map<std::string, std::uint64_t> resident_weight_sizes(const TargetModel& model, const Plan& plan, const BatchForwardOptions& options,
                                                           const strix::weight::hybrid_rot_lut::RoutedPlan* routed_plan, bool hybrid_head) {
    std::map<std::string, const ManifestTensor*> tensors;
    for (const auto& t : model.manifest.tensors) tensors.emplace(t.name, &t);
    std::set<std::string> names;
    for (const auto& s : plan.steps)
        for (const auto& w : s.weights)
            if (w.find("engram_embd") == std::string::npos) names.insert(w);
    const auto& c = model.config;
    const auto head = options.world == 2U ? ds41::vocab_slice(c.vocab_size, 2U, options.rank) : ds41::VocabSlice{0U, c.vocab_size};
    std::map<std::string, std::uint64_t> sizes;
    const auto replaced = trellis_replaced_names(plan, options);
    const auto k2_pack = k2_pack_for(options);
    for (const auto& n : names) {
        if (hybrid_head && n == "output.weight") continue;
#ifdef STRIX_HAVE_TIERSTREAM_HIP
        if (!options.native_experts.empty() && n.ends_with("_exps.weight")) continue;
#endif
        if (k2_skips(k2_pack, n)) continue;  // trellis routed bank (its own term, hybrid_bytes_for)
        if (routed_plan != nullptr && ds41::hybrid_rot_lut::routed_plan_skips_gguf_bank(*routed_plan, n)) continue;
        if (replaced.contains(n)) continue;  // trellis prefill binding: no Q8_0 copy (the trellis bytes are their own term)
        const std::uint64_t bytes = tensors.at(n)->byte_size;
        if (n.ends_with("_exps.weight") && batch_expert_tp(options, c.moe_intermediate_size))  // every expert's part
            sizes[n] = ds41::expert_tp::part_bytes(bytes, c.n_routed_experts, n.ends_with("ffn_down_exps.weight"), c.hidden_size);
        else if (n.ends_with("_exps.weight"))
            sizes[n] = bytes / c.n_routed_experts * strix::plan::uniform_rank_cut(c.n_routed_experts, options.world);
        else if (n == "output.weight") sizes[n] = bytes / c.vocab_size * head.count;
        else sizes[n] = bytes;
    }
    return sizes;
}
std::uint64_t resident_weight_bytes(const TargetModel& model, const Plan& plan, const BatchForwardOptions& options,
                                    const strix::weight::hybrid_rot_lut::RoutedPlan* routed_plan, bool hybrid_head) {
    std::uint64_t total = 0;
    for (const auto& entry : resident_weight_sizes(model, plan, options, routed_plan, hybrid_head)) total += entry.second;
    return total;
}

std::vector<ds41::pipe::LayerStateUse> batch_layer_state_uses(const TargetModel& model, const BatchForwardOptions& options) {
    if (options.layers == 0U || options.first_layer >= options.layers)
        throw std::invalid_argument("deepseek41 batch forward: first_layer must be in [0, layers)");
    const auto roles = ds41::attn::released_plan();
    ds41::pipe::BoundaryPlan cut;
    if (options.first_layer != 0U) cut = ds41::pipe::plan_boundary(model.layers, options.first_layer);
    return ds41::pipe::layer_state_uses(roles, options.first_layer, options.layers, cut);
}

// Device state of one request: for a whole forward every layer [0, layers); for a pipeline TAIL (first_layer > 0)
// its own layers [first_layer, layers) plus only the live-in KV/index mirrors of the cut before first_layer.
std::uint64_t slot_state_bytes(const TargetModel& model, const BatchForwardOptions& options) {
    namespace attn = ds41::attn;
    const auto roles = attn::released_plan();
    const auto uses = batch_layer_state_uses(model, options);
    std::uint64_t n = 0;
    for (std::uint32_t l = 0; l < options.layers; ++l) {
        const auto& u = uses[l];
        if (u.ring) n += std::uint64_t{AttentionHost::ring_capacity} * attn::kWindowEntryBytes;
        if (u.kv && options.pool_positions == 0U) {
            const std::uint64_t entries = options.max_positions / roles[l].ratio + 1U;
            n += entries * (attn::kKvEntryBytes + attn::kIdxEntryBytes);
        }
        if (u.compressor) n += 2U * (2U * attn::kHeadDim * 4U + 4U);
    }
    return n;
}

// KV pool: position units of the arenas (the pool's positions plus a slack of 16 per slot: a reservation is rounded up
// to a multiple of 8 plus 8, so every ratio's entry range starts aligned and holds positions / ratio + 1 entries).
std::uint64_t pool_bytes_for(const TargetModel& model, const BatchForwardOptions& options) {
    namespace attn = ds41::attn;
    const auto roles = attn::released_plan();
    const auto uses = batch_layer_state_uses(model, options);
    return batch_pool_storage_bytes(pool_units(options), roles, uses,
                                    attn::kKvEntryBytes + attn::kIdxEntryBytes);
}

// Activations and scratch of a step of up to max_rows rows (the constructor's allocations, term by term,
// excluding the optional resident screened LM head).
std::uint64_t base_workspace_bytes_for(const TargetModel& model, const BatchForwardOptions& options) {
    namespace attn = ds41::attn;
    const auto& c = model.config;
    const auto roles = attn::released_plan();
    const auto uses = batch_layer_state_uses(model, options);
    const std::uint64_t W = BatchForward::configured_row_limit(), D = attn::kHeadDim;
    const std::uint64_t H = c.hidden_size, hc = c.hc_mult, I = c.moe_intermediate_size, K = c.num_experts_per_tok, V = c.vocab_size;
    std::uint64_t max_count = 1;
    std::uint32_t source_ratio = 0;
    std::uint64_t n = 0;
    for (std::uint32_t l = 0; l < options.layers; ++l) {
        if (roles[l].owns_kv) max_count = std::max<std::uint64_t>(max_count, options.max_positions / roles[l].ratio + 1U);
        if (roles[l].candidate_source) source_ratio = roles[l].ratio;
        if (uses[l].topk) n += W * attn::kTopK * 4U + W * 4U;
        if (uses[l].compressor) n += 2U * W * D * 4U;  // compressor inputs
    }
    const std::uint64_t cand_bytes = source_ratio != 0U ? (options.max_positions / source_ratio + attn::kCandBlockSize) / attn::kCandBlockSize
                                                        : (max_count + attn::kCandBlockSize) / attn::kCandBlockSize;
    const std::uint64_t cols = model.engram.rows_per_token();
    const std::uint64_t site_width = std::max<std::uint64_t>({H, c.q_lora_rank, std::uint64_t{c.num_attention_heads} * c.head_dim,
                                                              std::uint64_t{c.o_groups} * c.o_lora_rank});
    std::uint32_t partial_blocks = 0;
    for (std::uint32_t r = 0; r < 2U; ++r)
        partial_blocks = std::max(partial_blocks, ds41::argmax_partial_blocks(ds41::vocab_slice(c.vocab_size, 2U, r).count));
    n += W * attn::hip::candidate_words(cand_bytes, 1U) * 4U + 2U * W * max_count * 4U;    // candidate bits, scores, keys
    n += W * attn::kIdxHeads * attn::kIdxDim * 4U + W * attn::kIdxHeads * 4U;              // iq, iw
    n += W * attn::hip::kIdxPrepBytes + W * attn::hip::kAttnGroupCount * 4U + 4U;          // qprep, tickets (+ router)
    n += W * attn::kHeads * attn::kMaxChunks * (2U + D) * 4U;                             // attention partials
    n += W * 8U + 3U * W * sizeof(attn::RopeRow);                                          // positions, RoPE rows
    n += 2U * W * hc * H * 4U;                                                             // streams
    if (options.capture_main_hidden) n += 3U * W * hc * H * 4U;                            // captured layer inputs
    n += W * H * 4U + W * c.q_lora_rank * 4U + 2U * W * c.num_attention_heads * c.head_dim * 4U + W * c.head_dim * 4U;  // x qr q o kv
    n += W * c.o_groups * c.o_lora_rank * 4U + 2U * W * H * 4U + W * K * H * 4U + 3U * W * H * 4U;  // o_low y shared raw low high h
    n += W * V * 4U;                                                                       // logits
    if (options.sampling) {
        if (options.world == 2U) n += 2U * W * ((V + 1U) / 2U) * sizeof(float);            // packed sampled slices
        if (options.rank == 0U) n += HipTokenSamplerDevice::scratch_bytes(c.vocab_size, BatchForward::max_rows);
    }
    n += std::uint64_t{model.engram.layer_ids.size()} * W * cols * 264U + W * cols * 256U * 4U + W * H * (hc + 1U) * 4U;  // Engram
    if (options.world == 2U) n += 2U * (std::min<std::uint64_t>(W, 8U) * H * (hc + 1U) / 2U) * 4U;  // Engram TP halves (tx rx)
    n += W * c.n_routed_experts * 4U + 2U * W * K * 4U + W + 2U * W * 4U;                  // scores route_w ids image token pos
    n += 2U * W * sizeof(ds41::HcMix) + ds41::hc_mix_partial_floats(static_cast<std::uint32_t>(W), static_cast<std::uint32_t>(H)) * 4U;
    n += ds41::hc_site_counter_count(static_cast<std::uint32_t>(W)) * 4U;
    n += W * site_width + 2U * W * site_width / 32U * 4U;                                  // site A8
    n += W * c.num_attention_heads * c.head_dim + 2U * W * c.num_attention_heads * c.head_dim / 32U * 4U;  // attention output A8
    n += W * H + 2U * W * H / 32U * 4U;                                                    // FFN input A8
    n += W * K * I + 2U * W * K * I / 32U * 4U + W * I + 2U * W * I / 32U * 4U;            // expert activations A8
    n += (W * partial_blocks + 5U * W) * sizeof(ds41::ArgmaxCandidate);                     // argmax
    n += 2U * W * sizeof(LogprobPartial);                                                 // score_own, score_other (also when scoring is off)
    n += 2U * W * H * 4U;  // half sums
    n += 6U * (W * K + 1U) * 4U + 2U * std::max<std::uint64_t>(options.layers, 1U) * 4U;                                                // built routes
    if (!ds41::trellis_env_spec().empty()) {
        n += 3U * W * I * 4U;  // trellis gate up act
        if (const char* t = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_SHEXP_TP"); t != nullptr && *t == '1') n += W * H * 4U;  // shexp-tp rank 1 partial
    }
    return n;
}

// Resident bytes of the opt-in screened greedy LM head (STRIX_DS41_SCREENED_LM_HEAD=1; Q8_0 x FP32 plane + scratch).
std::uint64_t screened_head_bytes_for(const TargetModel& model, const BatchForwardOptions& options,
                                      bool hybrid_head, bool trellis_head, bool packed_head) {
    if (options.world != 1U || options.gather_logits || options.slice_logits ||
        hybrid_head || trellis_head || packed_head)
        return 0U;
    if (!strix::envcfg::flag("STRIX_DS41_SCREENED_LM_HEAD", false) || !core::screened_head_plan::enabled())
        return 0U;
    const auto& c = model.config;
    if (c.hidden_size % 32U != 0U) return 0U;
    const ManifestTensor* out_tensor = nullptr;
    for (const auto& t : model.manifest.tensors) {
        if (t.name == "output.weight") {
            out_tensor = &t;
            break;
        }
    }
    if (out_tensor == nullptr || out_tensor->ggml_type != 8U) return 0U;
    const unsigned rows = c.vocab_size;
    const unsigned width = c.hidden_size;
    const unsigned bits = core::screened_head_plan::kQ8PlaneBits;
    if (!core::screened_head_plan::head_shape_supported(out_tensor, rows, width, bits)) return 0U;
    const unsigned lanes = std::min<unsigned>(BatchForward::configured_row_limit(), core::screened_head_plan::kMaxLanes);
    if (lanes == 0U) return 0U;
    const std::size_t q8_stride = std::size_t{width / 32U} * 34U;
    if (q8_stride > std::numeric_limits<std::size_t>::max() / rows) return 0U;
    if (const auto opt = core::tiered_head::resolve(); opt.enabled) {
        const core::tiered_head::Shape shape{
            rows, width, core::tiered_head::Format::q8_0, q8_stride, core::tiered_head::Order::dense16, 0.0F};
        if (!core::hip_tiered_head::admitted(shape) || !opt.shortlist || opt.shortlist > core::tiered_head::max_shortlist)
            return 0U;
        const core::tiered_head::Layout layout{
            rows, width, std::min(opt.hot, rows), std::min(opt.shortlist, rows)};
        const std::uint64_t plane_bytes =
            std::uint64_t{layout.words()} * sizeof(std::uint32_t) +
            std::uint64_t{layout.scales()} * sizeof(std::uint16_t) +
            std::uint64_t{rows} * sizeof(core::tiered_head::Radius);
        const unsigned cap = std::min(lanes, core::tiered_head::max_lanes);
        return plane_bytes +
               core::tiered_head::scratch_layout(layout, cap).bytes +
               std::uint64_t{core::tiered_head::max_lanes} * sizeof(core::tiered_head::Stats);
    }
    const auto layout = core::screened_head::plane_layout(width, bits);
    const std::uint64_t plane_bytes = std::uint64_t{rows} * (layout.row_bytes + 2U * sizeof(float));
    const std::uint64_t scratch_bytes =
        lanes == 1U
            ? core::screened_head_plan::scratch_layout(rows, core::hip_screened_head::ResidentScreen::kCapacity).bytes
            : core::screened_head_plan::lanes_layout(rows, core::hip_screened_head::ResidentScreen::kCapacity, lanes).bytes;
    return plane_bytes + scratch_bytes;
}

std::uint64_t workspace_bytes_for(const TargetModel& model, const BatchForwardOptions& options,
                                  bool hybrid_head, bool trellis_head, bool packed_head) {
    return base_workspace_bytes_for(model, options) +
           screened_head_bytes_for(model, options, hybrid_head, trellis_head, packed_head);
}

// Device bytes of the trellis sites this rank prepares for `options` (STRIX_DS41_TRELLIS / _MIX, _SITES, _SHEXP_TP,
// _HEADOUT, _OA_GROUP): the prepared weights (trellis + suh + svh of every distinct pack tensor or slice), the context's
// x / y staging, the HEADOUT row buffers and the o_a group runner's staging; the library workspaces are queried from the
// library at load (BatchForward::trellis_library_bytes()). The same selection as the constructor (checked there).
struct TrellisBytes {
    std::uint64_t weights = 0, staging = 0, head_rows = 0, oa_staging = 0;
    bool has_head = false;
    [[nodiscard]] std::uint64_t total() const noexcept { return weights + staging + head_rows + oa_staging; }
};
TrellisBytes trellis_bytes_for(const TargetModel& model, const Plan& plan, const BatchForwardOptions& options) {
    TrellisBytes out;
    const auto spec = ds41::trellis_env_spec();
    if (spec.empty()) return out;
    ds41::TrellisPack pack(spec);
    pack.require_source_revision(model.manifest.source_revision);
    const char* sites_env = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_TRELLIS_SITES");
    const auto classes = ds41::parse_trellis_site_classes(sites_env != nullptr ? sites_env : "");
    const auto& c = model.config;
    const bool distributed = options.world == 2U;
    const bool tp = distributed && options.tp_attention;
    std::set<std::string> seen;
    std::uint32_t max_columns = 128, max_rows = 128;
    const auto add = [&](const std::string& pack_name, const ds41::TrellisSlice& slice = {}) {
        const auto info = pack.info(pack_name);
        if (!info) throw std::runtime_error("deepseek41 batch forward: the trellis pack has no " + pack_name);
        std::uint32_t rows = info->rows, columns = info->columns;
        if (slice.kind == ds41::TrellisSlice::Kind::rows) rows = slice.count;
        if (slice.kind == ds41::TrellisSlice::Kind::columns) columns = slice.count;
        max_columns = std::max(max_columns, columns);
        max_rows = std::max(max_rows, rows);
        if (seen.insert(pack_name + "@" + slice.describe()).second) out.weights += ds41::trellis_site_bytes(*info, slice);
        return *info;
    };
    const auto pack_of = [](const std::string& model_name, int group = -1) { return *ds41::trellis_pack_name(model_name, group); };
    const char* shexp_tp_env = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_SHEXP_TP");
    const bool shexp_tp = shexp_tp_env != nullptr && *shexp_tp_env == '1';
    std::uint32_t head_slices = 0, head_count = 0;
    for (const auto& st : plan.steps) {
        if (ds41::trellis_dense_full_enabled() && (st.op == Op::q_a || st.op == Op::kv) &&
            ds41::trellis_class_enabled(classes, st.weights[0])) add(pack_of(st.weights[0]));
        if (st.op == Op::shared_expert && ds41::trellis_class_enabled(classes, st.weights[0])) {
            if (shexp_tp) {
                for (std::uint32_t r = 0; r < ds41::shexp_tp_ranks; ++r) {
                    if (distributed && r != options.rank) continue;
                    const auto gu = ds41::shexp_tp_gate_up_slice(c.moe_intermediate_size, r), dn = ds41::shexp_tp_down_slice(c.moe_intermediate_size, r);
                    add(pack_of(st.weights[0]), gu);
                    add(pack_of(st.weights[1]), gu);
                    add(pack_of(st.weights[2]), dn);
                }
            } else {
                for (std::size_t k = 0; k < 3U; ++k) add(pack_of(st.weights[k]));
                const auto info = pack.info(pack_of(st.weights[0]));
                if (ds41::trellis_dense_row_slices_enabled() && info->bits == 4U && info->rows == 2304U)
                    for (std::size_t k = 0; k < 2U; ++k)
                        for (std::uint32_t first : {0U, 1152U})
                            add(pack_of(st.weights[k]), {ds41::TrellisSlice::Kind::rows, first, 1152U});
            }
        }
        if (st.op == Op::head && ds41::trellis_class_enabled(classes, "output.weight"))
            for (std::uint32_t r = 0; r < 2U; ++r) {
                if (distributed && r != options.rank) continue;
                const auto sl = ds41::vocab_slice(c.vocab_size, 2U, r);
                add("head", {ds41::TrellisSlice::Kind::rows, sl.first, sl.count});
                if (head_slices == 0U) head_count = sl.count;
                ++head_slices;
            }
    }
    const std::uint32_t first_rank = tp ? options.rank : 0U, ranks = tp ? 1U : 2U;
    const std::uint32_t q_rows = c.num_attention_heads / 2U * c.head_dim, o_half = c.o_groups * c.o_lora_rank / 2U;
    std::uint32_t oa_groups = 0, oa_columns = 0, oa_rows = 0;
    bool oa_first_layer = true;
    for (const auto& st : plan.steps) {
        if (st.layer < 0 || (st.op != Op::q_b && st.op != Op::o_a && st.op != Op::o_b)) continue;
        if (!ds41::trellis_class_enabled(classes, st.weights[0])) continue;
        std::uint32_t layer_groups = 0;
        for (std::uint32_t r = first_rank; r < first_rank + ranks; ++r) {
            if (st.op == Op::q_b) add(pack_of(st.weights[0]), {ds41::TrellisSlice::Kind::rows, r * q_rows, q_rows});
            else if (st.op == Op::o_b) add(pack_of(st.weights[0]), {ds41::TrellisSlice::Kind::columns, r * o_half, o_half});
            else
                for (std::uint32_t g = r * (c.o_groups / 2U); g < (r + 1U) * (c.o_groups / 2U); ++g) {
                    const auto info = add(pack_of(st.weights[0], static_cast<int>(g)));
                    ++layer_groups;
                    oa_columns = info.columns;
                    oa_rows = info.rows;
                }
        }
        if (st.op == Op::o_a && oa_first_layer) {
            oa_groups = layer_groups;
            oa_first_layer = false;
        }
    }
    if (seen.empty()) return out;
    out.has_head = head_slices != 0U;
    out.staging = ds41::TrellisContext::staging_bytes_for(max_columns, max_rows);
    out.head_rows = ds41::head_rows_buffer_bytes(false, head_slices != 0U && ds41::trellis_headout_enabled(),
                                                 head_slices, BatchForward::configured_row_limit(), head_count);
    if (oa_groups != 0U && ds41::trellis_oa_group_mode() != 0)
        out.oa_staging = ds41::TrellisGroupRunner::staging_bytes_for(oa_groups, oa_columns, oa_rows);
    return out;
}

// Device bytes of an admitted hybrid rot-lut overlay at the configured step limit: the resident HybridDevice
// head + input packs (`planned_device_bytes`), any `head_rows` buffer not already owned by trellis HEADOUT,
// and any replaced routed-expert pair banks + pair workspace (`routed`).
bool batch_shared_split_enabled(const BatchForwardOptions& options) {
    const char* mode = envcfg::lookup_unrecorded("STRIX_DS41_BATCH_SHARED");
    return options.world == 2U && mode != nullptr && std::string_view(mode) == "split";
}

unsigned batch_dense6_max_rows_from_env() {
    static const unsigned limit = ds41::hybrid_rot_lut::batch_dense6_max_rows(
        envcfg::lookup_unrecorded("STRIX_DS41_ROT_LUT_DENSE6_MAX_ROWS"));
    return limit;
}

auto batch_overlay(const TargetModel& model, const BatchForwardOptions& options, const std::string* regime = nullptr) {
    namespace hy = strix::weight::hybrid_rot_lut;
    const auto& request = hy::process_request();
    if (!request.on()) return hy::Overlay{};
    static const bool enabled = envcfg::flag("STRIX_DS41_ROT_LUT_DENSE6", false, EnvFlagMatch::exact);
    const auto family = ds41::hybrid_rot_lut::batch_family(enabled && ds41::trellis_env_spec().empty(), request.tier);
    auto overlay = regime ? hy::Overlay::open(family, request, *regime, std::cerr) : hy::Overlay::probe(family, request);
    if (!family.bound || !overlay.on()) return overlay;
    const auto& c = model.config;
    const auto sites = ds41::hybrid_rot_lut::batch_sites(
        overlay.sites(), options.first_layer, options.layers, c.hidden_size, c.moe_intermediate_size,
        c.q_lora_rank, c.head_dim, batch_shared_split_enabled(options));
    overlay.retain_bound([&](const auto& site) {
        return (site.role != hy::Role::dense && site.role != hy::Role::shared_expert) || sites.contains(site.tensor);
    });
    return overlay;
}

struct HybridBytes {
    std::uint64_t device = 0, head_rows = 0, routed = 0, k2 = 0;
    [[nodiscard]] std::uint64_t total() const noexcept { return device + head_rows + routed + k2; }
};
strix::weight::hybrid_rot_lut::RoutedPlan plan_routed_for(const TargetModel& model,
                                                          const strix::weight::hybrid_rot_lut::Overlay& overlay) {
    if (!overlay.on()) return {};
    const auto& c = model.config;
    return ds41::hybrid_rot_lut::plan_routed(overlay.sites(), c.num_hidden_layers, c.n_routed_experts, c.hidden_size,
                                             c.moe_intermediate_size);
}
HybridBytes hybrid_bytes_for(const TargetModel& model, const BatchForwardOptions& options, bool trellis_headout,
                             const strix::weight::hybrid_rot_lut::Overlay& overlay,
                             const strix::weight::hybrid_rot_lut::RoutedPlan* routed_plan = nullptr) {
    namespace hy = strix::weight::hybrid_rot_lut;
    const auto& c = model.config;
    const std::uint32_t W = BatchForward::configured_row_limit();
    const bool distributed = options.world == 2U;
    HybridBytes out;
    out.device = hy::planned_device_bytes(overlay, W, {}, nullptr);
    for (const auto& site : overlay.sites())
        if (site.bound && site.role == hy::Role::shared_expert) {
            out.device += 2ULL * W * c.moe_intermediate_size * sizeof(float);
            break;
        }
    if (hy::head_shape_admitted(overlay, c.vocab_size, c.hidden_size)) {
        const std::uint32_t head_slices = distributed ? 1U : 2U;
        const auto first = ds41::vocab_slice(c.vocab_size, 2U, distributed ? options.rank : 0U);
        out.head_rows = ds41::extra_hybrid_head_rows_bytes(true, trellis_headout, head_slices, W, first.count);
    }
    if (routed_plan != nullptr && routed_plan->replaced != 0U) {
        const bool expert_tp = batch_expert_tp(options, c.moe_intermediate_size);
        const auto resident = plan::uniform_rank_range(c.n_routed_experts, options.world, options.rank);
        const unsigned ef = expert_tp ? 0U : resident.begin;
        const unsigned ee = expert_tp ? c.n_routed_experts : resident.end;
        out.routed = ds41::hybrid_rot_lut::routed_planned_device_bytes(
            *routed_plan, options.first_layer, options.layers, c.hidden_size, c.moe_intermediate_size,
            c.n_routed_experts, ef, ee, options.world, options.rank, expert_tp, W, c.num_experts_per_tok);
    }
    if (const auto k2_pack = k2_pack_for(options); !k2_pack.empty()) {  // the images and the routed workspace of W rows
        const auto g = k2_geometry(model);
        // world 2: this rank's whole experts (the load's Experts::Options range), routed from global ids (shard)
        const auto resident = plan::uniform_rank_range(g.experts, options.world, options.rank);
        const std::uint32_t first = resident.begin, count = resident.count();
        ds41::k2::DeviceLayer shape;
        shape.expert_first = first;
        shape.expert_count = count;
        shape.hidden = g.hidden;
        shape.inter = shape.local = g.inter;
        shape.plan = ds41::k2::split_plan(g, ds41::k2::rank_slice(g, 0, 1));
        out.k2 = ds41::k2::planned_device_bytes(k2_pack, g, options.first_layer, options.layers, first, count) +
                 ds41::k2::routed_workspace_bytes(shape, W * static_cast<std::uint32_t>(c.num_experts_per_tok), distributed);
    }
    return out;
}

// This rank's residency ledger at the configured step limit: the footprint's terms (the step arena, the trellis
// head rows and any admitted hybrid overlay are sized for that limit), the device bytes already held when the forward
// loads, and the owners the caller declares it allocates afterwards.
batch_rows::Residency residency(const TargetModel& model, const Plan& plan, const BatchForwardOptions& options,
                                std::uint64_t held_at_load, const strix::weight::hybrid_rot_lut::Overlay& overlay,
                                const strix::weight::hybrid_rot_lut::RoutedPlan* routed_plan = nullptr) {
    const auto tb = trellis_bytes_for(model, plan, options);
    const auto hb = hybrid_bytes_for(model, options, tb.head_rows != 0U, overlay, routed_plan);
    batch_rows::ForwardBytes f;
    const bool hybrid_head = strix::weight::hybrid_rot_lut::head_shape_admitted(overlay, model.config.vocab_size, model.config.hidden_size);
    const bool packed_head = ds41::dense_u6::site("output.weight", ds41::dense_u6::mode_from_env());
    f.weights = resident_weight_bytes(model, plan, options, routed_plan, hybrid_head);
    f.trellis = tb.total();
    f.hybrid = hb.total();
    f.state_per_slot = slot_state_bytes(model, options);
    f.pool = pool_bytes_for(model, options);
    f.workspace = workspace_bytes_for(model, options, hybrid_head, tb.has_head, packed_head);
    f.slots = options.slots;
    return batch_rows::rank_residency(f, BatchForward::configured_row_limit(), held_at_load, options.resident_pending);
}

}  // namespace

BatchForward::Footprint BatchForward::footprint(const std::filesystem::path& gguf, const BatchForwardOptions& options) {
    namespace hy = strix::weight::hybrid_rot_lut;
    if (options.layers == 0U || options.first_layer >= options.layers)
        throw std::invalid_argument("deepseek41 batch forward: first_layer must be in [0, layers)");
    const auto model = validate_for_batch(gguf, options);
    const auto plan = build_decode_plan(model, options.first_layer, options.layers, options.first_layer == 0U, true);
    const auto tb = trellis_bytes_for(model, plan, options);
    const hy::Overlay hybrid_ov = batch_overlay(model, options);
    const auto routed_plan = plan_routed_for(model, hybrid_ov);
    const auto hb = hybrid_bytes_for(model, options, tb.head_rows != 0U, hybrid_ov, &routed_plan);
    const bool hybrid_head = hy::head_shape_admitted(hybrid_ov, model.config.vocab_size, model.config.hidden_size);
    const bool packed_head = ds41::dense_u6::site("output.weight", ds41::dense_u6::mode_from_env());
    return {resident_weight_bytes(model, plan, options, &routed_plan, hybrid_head), slot_state_bytes(model, options),
            workspace_bytes_for(model, options, hybrid_head, tb.has_head, packed_head), pool_bytes_for(model, options), tb.total(), hb.total()};
}

BatchForward::BatchForward(const std::filesystem::path& gguf, const BatchForwardOptions& options) : impl_(std::make_unique<Impl>()) {
    const auto t_load = std::chrono::steady_clock::now();
    auto& m = *impl_;
    m.options = options;
    if (options.layers == 0U || options.first_layer >= options.layers)
        throw std::invalid_argument("deepseek41 batch forward: first_layer must be in [0, layers)");
    if (options.world != 1U && options.world != 2U) throw std::invalid_argument("deepseek41 batch forward: world must be 1 or 2");
    if (options.world == 2U && (options.communicator == nullptr || options.rank > 1U))
        throw std::invalid_argument("deepseek41 batch forward: world 2 needs a communicator and rank 0 or 1");
    if (options.slots == 0U || options.slots > BatchForward::max_slots) throw std::invalid_argument("deepseek41 batch forward: 1..64 slots");
    if (options.gather_logits && options.world != 2U) throw std::invalid_argument("deepseek41 batch forward: gather_logits is a world-2 option");
    // An unusable STRIX_DS41_RANK_BUDGET_MIB is refused at load, whatever the step limit (STRIX_DS41_BATCH_ROWS was
    // refused when the limit was resolved).
    (void)batch_rows::parse_budget_mib(::strix::levers::raw("STRIX_DS41_RANK_BUDGET_MIB"));
    // Open and validate any requested hybrid rot-lut overlay on the host BEFORE budget admission so wide-batch
    // residency includes the exact HybridDevice + routed bank bytes and skips replaced incumbent expert banks.
    strix::weight::hybrid_rot_lut::Overlay hybrid_overlay;
    strix::weight::hybrid_rot_lut::RoutedPlan routed_plan;
    const std::string hybrid_regime = strix::profile::decline_regime("load", 0U, 0U, {}, options.rank);
    m.model = validate_for_batch(gguf, options);
    if (!m.model.slim_banks.empty()) std::fprintf(stderr, "deepseek41 batch forward: slim-banks=%s\n", m.model.slim_banks.c_str());
    m.plan = build_decode_plan(m.model, options.first_layer, options.layers, options.first_layer == 0U, true);
    bool segments_allowed = options.allow_graphs;
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    // A native FFN includes the device-gated export. It cannot be
    // captured independently of the surrounding transaction.
    segments_allowed = segments_allowed && options.native_experts.empty();
#endif
    const bool shared_overlap = strix::envcfg::flag("STRIX_DS41_SHARED_OVERLAP", false);
    if (segments_allowed && ::strix::envcfg::flag("STRIX_DS41_BATCH_GRAPHS", false, EnvFlagMatch::exact)) {
        // STRIX_DS41_BATCH_GRAPH_SPANS (default on with the graphs, =0 the two fixed segments per layer): every maximal
        // run of device-only steps between exchanges and position-dependent attention, one stage per first step.
        m.graph_spans = ::strix::envcfg::flag("STRIX_DS41_BATCH_GRAPH_SPANS", true, EnvFlagMatch::exact);
        m.segment_graphs = std::make_unique<Impl::SegmentGraphs>(
            std::max<std::size_t>(2U * std::size_t{options.layers}, m.plan.steps.size()),
            shared_overlap);  // admit the shared stream's fork/join event nodes
        std::fprintf(stderr, "deepseek41 batch forward: target graphs=%s\n", m.graph_spans ? "spans" : "segments");
    }
    if (strix::weight::hybrid_rot_lut::process_request().on())
        hybrid_overlay = batch_overlay(m.model, options, &hybrid_regime);
    routed_plan = plan_routed_for(m.model, hybrid_overlay);
    // A step limit above the qualified one is admitted before anything is allocated (strix/deepseek41_batch_rows.hpp):
    // a representable sampling mask, a route builder that takes the step's rows, and the rank's residency inside its budget.
    if (m.row_capacity > qualified_max_rows) {
        const std::string wide = "deepseek41 batch forward: a step limit of " + std::to_string(m.row_capacity) + " rows ";
        if (!batch_rows::sampling_admitted(m.row_capacity, options.sampling))
            throw std::invalid_argument(wide + "carries greedy rows only (sampled rows travel in a 64-bit row mask and chunked exchanges); "
                                               "load without sampling or keep STRIX_DS41_BATCH_ROWS at 64 or below");
        {
            const auto& cfg = m.model.config;
            const auto resident = plan::uniform_rank_range(cfg.n_routed_experts, options.world, options.rank);
            const bool every_expert = batch_expert_tp(options, cfg.moe_intermediate_size);
            const auto range = every_expert ? static_cast<std::uint32_t>(cfg.n_routed_experts) : static_cast<std::uint32_t>(resident.end - resident.begin);
            if (!ds41::build_routes_wide_available(static_cast<std::uint32_t>(cfg.num_experts_per_tok), range))
                throw std::invalid_argument(wide + "needs the compact split route builder (more than 16 rows in one launch): it is switched off "
                                                   "(STRIX_DS41_ROUTES_FAST / STRIX_MOE_BATCH_DECODE) or does not take this rank's " +
                                            std::to_string(range) + " experts at top-" + std::to_string(cfg.num_experts_per_tok));
        }
        std::size_t free_bytes = 0, total_bytes = 0;
        check(hipMemGetInfo(&free_bytes, &total_bytes), "memory info");
        const std::uint64_t held = total_bytes > free_bytes ? std::uint64_t{total_bytes} - free_bytes : 0U;
        const auto ledger = residency(m.model, m.plan, options, held, hybrid_overlay, &routed_plan);
        const auto verdict = batch_rows::check_budget(ledger, rank_budget(total_bytes));
        if (!verdict.fits)
            throw std::runtime_error(wide + "exceeds the rank residency budget (" + batch_rows::describe(ledger, verdict) +
                                     "); lower STRIX_DS41_BATCH_ROWS");
        std::fprintf(stderr, "deepseek41 batch forward rows=%u source=%s %s\n", m.row_capacity, resolved_row_limit().source,
                     batch_rows::describe(ledger, verdict).c_str());
    }
    m.file = std::make_unique<Mapped>(gguf);
    for (const auto& t : m.model.manifest.tensors) m.tensors.emplace(t.name, &t);
    {
        auto path = options.weights_overlay;
        if (const char* e = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_OVERLAY"); path.empty() && e != nullptr && *e != 0) path = e;
        if (!path.empty()) m.overlay = std::make_unique<ds41::WeightOverlay>(path, m.model.manifest);
    }
    check(hipStreamCreateWithFlags(&m.stream, hipStreamNonBlocking), "stream");
    // STRIX_DS41_SHARED_OVERLAP=1 (exact, default off): the shared expert's queue and its fork / join events
    // (Impl::shared_stream); admitted below once the shared expert's mode is known, else released.
    if (shared_overlap) {
        check(hipStreamCreateWithFlags(&m.shared_stream, hipStreamNonBlocking), "shared overlap stream");
        check(hipEventCreateWithFlags(&m.shared_fork, hipEventDisableTiming), "shared overlap fork event");
        check(hipEventCreateWithFlags(&m.shared_join, hipEventDisableTiming), "shared overlap join event");
    }
    const auto& c = m.model.config;
    {
        const auto resident = plan::uniform_rank_range(c.n_routed_experts, options.world, options.rank);
        m.expert_first = resident.begin;
        m.expert_end = resident.end;
        m.expert_tp = batch_expert_tp(options, c.moe_intermediate_size);  // default on since P16
        if (m.expert_tp) {
            if (!m.distributed() || c.moe_intermediate_size != ds41::expert_tp::inter)
                throw std::invalid_argument("deepseek41 batch forward: STRIX_DS41_EXPERT_TP=1 needs two ranks and I = 2304");
            m.expert_first = 0;
            m.expert_end = c.n_routed_experts;
        }
        m.head_slice = m.distributed() ? ds41::vocab_slice(c.vocab_size, 2U, options.rank) : ds41::VocabSlice{0U, c.vocab_size};
    }
    // Bind all requested windows before skipping the incumbent. A declined window still needs GGUF.
    if (hybrid_overlay.on()) {
        // The same binding as DeviceForward (the rank command line): the overlay's head as row windows of this
        // process's vocabulary slices.
        // Every refusal is a strix-decline/v1 record of the shared contract; the incumbent then serves every lane.
        m.hybrid = strix::hip_rot_lut::HybridDevice::load(
            hybrid_overlay, m.row_capacity, std::cerr, {}, nullptr);
        for (std::uint32_t r = 0; r < 2U && m.hybrid.head(); ++r) {
            if (m.distributed() && r != options.rank) continue;
            const auto sl = ds41::vocab_slice(c.vocab_size, 2U, r);
            const auto window = m.hybrid.head_window(c.vocab_size, c.hidden_size, sl.first, sl.count, std::cerr);
            if (!window) {  // nothing is half bound
                m.hybrid_head.clear();
                m.hybrid = {};
                break;
            }
            m.hybrid_head.emplace_back(sl, window);
        }
    }
    const bool tp = m.distributed() && options.tp_attention;
    std::set<std::string> names;
    for (const auto& s : m.plan.steps)
        for (const auto& w : s.weights)
            if (w.find("engram_embd") == std::string::npos) names.insert(w);
    DirectLoader loader(gguf);
    std::unique_ptr<DirectLoader> overlay_loader;
    if (m.overlay) overlay_loader = std::make_unique<DirectLoader>(m.overlay->path());
    const std::function<void()> loaded = [&] { loader.ready(); if (overlay_loader) overlay_loader->ready(); };
    ds41::prepared::HipLoader prepared(gguf, m.overlay ? m.overlay->path() : std::filesystem::path{}, m.model, options.rank, options.world, m.expert_tp);
    const bool use_router_bf16 = strix::env_flag_default_on("STRIX_DS41_ROUTER_BF16", strix::EnvFlagMatch::first_character);
    const bool use_f16_as_f8 = strix::env_flag_default_on("STRIX_DS41_F16_AS_F8", strix::EnvFlagMatch::first_character);
    const bool use_packed = strix::env_flag_default_on("STRIX_DS41_BATCH_PACKED", strix::EnvFlagMatch::first_character);  // P11: +4-7.5 % at N <= 4 with c-u6, same bits
    // Opt-in onfly U6 dense weights (default off: no tensor below takes the branch, every load unchanged)
    const auto dense_u6 = ds41::dense_u6::mode_from_env();
    ds41::RequantU6Stats u6_stats;
    std::size_t u6_tensors = 0;
    std::uint64_t u6_q8_bytes = 0, u6_bytes = 0;
    m.trellis_replaced = trellis_replaced_names(m.plan, options);
    const auto k2_pack = k2_pack_for(options);
    for (const auto& n : names) {
#ifdef STRIX_HAVE_TIERSTREAM_HIP
        if (!options.native_experts.empty() && n.ends_with("_exps.weight")) continue;
#endif
        if (k2_skips(k2_pack, n)) continue;  // plan-time skip: replaced by the trellis routed bank (STRIX_DS41_K2_EXPERTS)
        if (ds41::hybrid_rot_lut::routed_plan_skips_gguf_bank(routed_plan, n)) continue;  // plan-time skip: replaced by rot-lut routed bank
        if (n == "output.weight" && !m.hybrid_head.empty()) continue;
        if (m.trellis_replaced.contains(n)) {  // plan-time skip: every reader runs the trellis site (checked after preparing them)
            const auto* t = m.tensors.at(n);
            m.trellis_replaced_bytes += n == "output.weight" ? t->byte_size / c.vocab_size * m.head_slice.count : t->byte_size;
            continue;
        }
        const auto* t = m.tensors.at(n);
        const auto* over = m.overlay ? m.overlay->find(n) : nullptr;
        if (over == nullptr && use_f16_as_f8 && n.ends_with("engram_kv.weight")) {
            const auto f16 = m.host_tensor(n);
            const auto packed = ds41::pack_f16_as_f8(
                std::span<const std::uint16_t>(reinterpret_cast<const std::uint16_t*>(f16.data()), f16.size() / 2U), t->dimensions[0]);
            if (packed) {
                Dev<std::uint8_t> d(packed->size());
                check(hipMemcpy(d.p, packed->data(), packed->size(), hipMemcpyHostToDevice), "F8 weight upload");
                m.f8.insert(n);
                m.fixed_bytes += d.n;
                m.compact_saved += t->byte_size - d.n;
                m.weights.emplace(n, std::move(d));
                continue;
            }
        }
        if (over == nullptr && use_router_bf16 && n.ends_with("ffn_gate_inp.weight")) {  // exact BF16 copy of an F32 router
            const auto f32 = m.host_tensor(n);
            std::vector<std::uint16_t> half(f32.size() / 4U);
            bool exact = true;
            for (std::size_t i = 0; i < half.size(); ++i) {
                std::uint32_t u;
                std::memcpy(&u, f32.data() + 4U * i, 4);
                exact = exact && (u & 0xffffU) == 0U;
                half[i] = static_cast<std::uint16_t>(u >> 16U);
            }
            if (exact) {
                Dev<std::uint8_t> d(half.size() * 2U);
                check(hipMemcpy(d.p, half.data(), half.size() * 2U, hipMemcpyHostToDevice), "BF16 router upload");
                m.router_bf16.insert(n);
                m.fixed_bytes += d.n;
                m.compact_saved += t->byte_size - d.n;
                m.weights.emplace(n, std::move(d));
                continue;
            }
        }
        std::uint64_t offset = over != nullptr ? over->absolute_offset : t->absolute_offset, bytes = t->byte_size;
        if (n.ends_with("_exps.weight")) {
            const auto& cfg = m.model.config;
            const bool down = n.ends_with("ffn_down_exps.weight");
            const auto count = m.expert_tp ? ds41::expert_tp::part_bytes(bytes, cfg.n_routed_experts, down, cfg.hidden_size)
                                         : bytes / cfg.n_routed_experts * (m.expert_end - m.expert_first);
            // Allocation is also needed by the fallback; avoid allocating this speculative destination
            // unless a validated artifact is available (explicit or discovered).
            if (prepared.active()) {
                Dev<std::uint8_t> d(count);
                if (prepared.load(n, count, d.p, m.stream)) {
                    m.expert_bytes += m.expert_tp ? count / cfg.n_routed_experts : bytes / cfg.n_routed_experts;
                    m.weights.emplace(n, std::move(d));
                    continue;
                }
            }
        }
        if (m.expert_tp && n.ends_with("_exps.weight")) {  // this rank's part of every expert (ds41_expert_tp.hpp)
            const bool down = n.ends_with("ffn_down_exps.weight");
            Dev<std::uint8_t> d(ds41::expert_tp::part_bytes(bytes, c.n_routed_experts, down, c.hidden_size));
            auto& from = over != nullptr ? *overlay_loader : loader;
            ds41::expert_tp::load_part([&](std::uint64_t o, std::uint64_t b, std::uint8_t* dst) { from.load(o, b, dst); }, offset, bytes,
                                       c.n_routed_experts, down, c.hidden_size, options.rank, d.p, m.stream, loaded);
            m.expert_bytes += d.n / c.n_routed_experts;  // one expert's part, summed over the layers below
            m.weights.emplace(n, std::move(d));
            continue;
        }
        if (n.ends_with("_exps.weight")) {  // [experts][rows][row bytes]: this rank's expert range only
            const std::uint64_t per = bytes / c.n_routed_experts;
            offset += per * m.expert_first;
            bytes = per * (m.expert_end - m.expert_first);
            m.expert_bytes += per;  // gate + up + down of one expert, summed over the layers below
        } else if (n == "output.weight") {  // [vocab][row bytes]: this rank's vocabulary slice only
            const std::uint64_t per = bytes / c.vocab_size;
            offset += per * m.head_slice.first;
            bytes = per * m.head_slice.count;
        }
        const bool site = n.ends_with("attn_q_a.weight") || n.ends_with("attn_q_b.weight") || n.ends_with("attn_kv.weight") ||
                          n.ends_with("attn_output_a.weight") || n.ends_with("attn_output_b.weight") || n == "output.weight" ||
                          n.ends_with("_shexp.weight");
        std::optional<ds41::PackedChoice> choice;
        if (over != nullptr && use_packed && site) choice = ds41::choose_packing(m.overlay->bytes(*over));
        Dev<std::uint8_t> d;
        if (choice) {  // packed rows of this rank's range (the whole tensor, or its vocabulary slice)
            const auto packed = ds41::pack_rows(m.overlay->bytes(*over).subspan(offset - over->absolute_offset, bytes), t->dimensions[0],
                                                *choice, ds41::PackedLayout::interleaved);
            d = Dev<std::uint8_t>(packed.size());
            check(hipMemcpy(d.p, packed.data(), packed.size(), hipMemcpyHostToDevice), "packed weight upload");
            if (choice->kind == ds41::PackedKind::cb4) {
                std::array<std::uint32_t, 4> words{};
                std::memcpy(words.data(), choice->table.data(), 16);
                m.cb4.emplace(n, words);
            } else {
                m.uniform.emplace(n, static_cast<std::uint32_t>(choice->kind));
            }
            m.compact_saved += bytes - packed.size();
            bytes = packed.size();
        } else if (over == nullptr && t->ggml_type == 8U && ds41::dense_u6::site(n, dense_u6)) {
            // onfly U6 (STRIX_DS41_DENSE_U6): this rank's Q8_0 range requantized and packed, read as packed = 6 rows
            const auto packed = ds41::dense_u6::convert(m.host_tensor(n).subspan(offset - t->absolute_offset, bytes), t->dimensions[0], u6_stats);
            d = Dev<std::uint8_t>(packed.size());
            check(hipMemcpy(d.p, packed.data(), packed.size(), hipMemcpyHostToDevice), "onfly U6 weight upload");
            m.uniform.emplace(n, static_cast<std::uint32_t>(ds41::PackedKind::u6));
            ++u6_tensors;
            u6_q8_bytes += bytes;
            u6_bytes += packed.size();
            m.compact_saved += bytes - packed.size();
            bytes = packed.size();
        } else {
            d = Dev<std::uint8_t>(bytes);
            (over != nullptr ? *overlay_loader : loader).load(offset, bytes, d.p);
        }
        // bytes every step reads: all non-expert weights except the embedding table (one row per token) and, with
        // TP, the other rank's halves of q_b, wo_a and wo_b
        if (!n.ends_with("_exps.weight") && n != "token_embd.weight")
            m.fixed_bytes += tp && (n.ends_with("attn_q_b.weight") || n.ends_with("attn_output_a.weight") || n.ends_with("attn_output_b.weight"))
                                 ? bytes / 2U
                                 : bytes;
        m.weights.emplace(n, std::move(d));
    }
    loaded();  // end-of-load publication: the one wait for every tensor queued above
    ds41::dense_u6::report("deepseek41 batch forward", dense_u6, u6_tensors, u6_q8_bytes, u6_bytes, u6_stats);
    if (u6_tensors != 0U) m.dense_u6_suffix = ds41::dense_u6::identity_suffix(dense_u6);
    prepared.report();
    ds41::prepared::device_hashes(m.weights, options.rank, m.stream);
    m.expert_bytes /= std::max<std::uint32_t>(options.layers - options.first_layer, 1U);  // per active layer (every layer has the same expert shapes)
    // trellis sites (default off), prepared as in DeviceForward; the Q8_0 / packed copies stay loaded (prefill)
    if (const auto spec = ds41::trellis_env_spec(); !spec.empty()) {  // STRIX_DS41_TRELLIS or STRIX_DS41_TRELLIS_MIX
        m.trellis_pack = std::make_unique<ds41::TrellisPack>(spec);
        m.trellis_pack->require_source_revision(m.model.manifest.source_revision);
        m.trellis = std::make_unique<ds41::TrellisContext>();
        const char* sites = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_TRELLIS_SITES");
        m.trellis_classes = ds41::parse_trellis_site_classes(sites != nullptr ? sites : "");
        if (m.trellis_classes.empty())
            std::fprintf(stderr, "ds41 trellis: STRIX_DS41_TRELLIS is set but no site class is selected (STRIX_DS41_TRELLIS_SITES empty): "
                                 "no site reads the pack\n");
        const auto prepare = [&](const std::string& name, const ds41::TrellisSlice& slice = {}) {
            const auto pack_name = ds41::trellis_pack_name(name);
            if (!pack_name) throw std::logic_error("deepseek41 batch forward: no trellis name for " + name);
            const auto& site = m.trellis->prepare(*m.trellis_pack, *pack_name, slice);
            m.trellis_sites[name] = &site;
            return &site;
        };
        for (auto& s : m.plan.steps) {
            if (ds41::trellis_dense_full_enabled() && (s.op == Op::q_a || s.op == Op::kv) &&
                ds41::trellis_class_enabled(m.trellis_classes, s.weights[0])) {
                const auto* site = prepare(s.weights[0]);
                s.identity = ds41::trellis_step_identity(site->bits, s.op == Op::q_a ? "q_a" : "kv");
            }
            if (s.op == Op::shared_expert && ds41::trellis_class_enabled(m.trellis_classes, s.weights[0])) {
                if (const char* t = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_SHEXP_TP"); t != nullptr && *t == '1') {
                    // ds41-trellis-k5-v1:shexp-tp, the same slices as DeviceForward (world 2: own; one process: both)
                    const std::uint32_t inter = c.moe_intermediate_size;
                    if (m.trellis_shexp_tp.empty()) m.trellis_shexp_tp.assign(c.num_hidden_layers, {});
                    auto& slices = m.trellis_shexp_tp.at(static_cast<std::size_t>(s.layer));
                    for (std::uint32_t r = 0; r < ds41::shexp_tp_ranks; ++r) {
                        if (m.distributed() && r != options.rank) continue;
                        const auto gu = ds41::shexp_tp_gate_up_slice(inter, r), dn = ds41::shexp_tp_down_slice(inter, r);
                        ds41::ShexpTpSlices sl;
                        sl.gate = prepare(s.weights[0], gu);
                        sl.up = prepare(s.weights[1], gu);
                        sl.down = prepare(s.weights[2], dn);
                        slices.push_back(sl);
                    }
                    for (std::size_t k = 0; k < 3U; ++k) {
                        const auto& f = slices.front();
                        m.trellis_sites[s.weights[k]] = k == 0U ? f.gate : k == 1U ? f.up : f.down;
                    }
                    s.identity = ds41::trellis_shexp_step_identity(slices.front().gate->bits, slices.front().down->bits, true);
                } else {
                    const auto* gate = prepare(s.weights[0]);
                    (void)prepare(s.weights[1]);
                    const auto* down = prepare(s.weights[2]);
                    // K4 whole-2304 and row-1152 products both use legacy S16 and H128 blocks.
                    // Keep the whole down product and its original association of sums.
                    if (ds41::trellis_dense_row_slices_enabled() && gate->bits == 4U && gate->rows == 2304U) {
                        auto& halves = m.trellis_shared_halves[s.layer];
                        for (const auto& w : {s.weights[0], s.weights[1]})
                            for (std::uint32_t first : {0U, 1152U})
                                halves.push_back(&m.trellis->prepare(*m.trellis_pack, *ds41::trellis_pack_name(w),
                                    {ds41::TrellisSlice::Kind::rows, first, 1152U}));
                    }
                    s.identity = ds41::trellis_shexp_step_identity(gate->bits, down->bits, false);
                }
            }
            if (s.op == Op::head && ds41::trellis_class_enabled(m.trellis_classes, "output.weight")) {
                for (std::uint32_t r = 0; r < 2U; ++r) {
                    if (m.distributed() && r != m.options.rank) continue;
                    const auto sl = ds41::vocab_slice(m.model.config.vocab_size, 2U, r);
                    m.trellis_head.emplace_back(sl, prepare("output.weight", {ds41::TrellisSlice::Kind::rows, sl.first, sl.count}));
                }
                s.identity = ds41::trellis_step_identity(m.trellis_head.back().second->bits, "head");
                m.headout = ds41::trellis_headout_enabled();
            }
        }
        // attention projections (docs/models/deepseek-v4.1/trellis-k5-v1.md, q_b / o_a / o_b), the same linears as DeviceForward
        m.trellis_attn.assign(c.num_hidden_layers, {});
        {
            const std::uint32_t first_rank = tp ? options.rank : 0U, ranks = tp ? 1U : 2U;
            const std::uint32_t q_rows = c.num_attention_heads / 2U * c.head_dim, o_half = c.o_groups * c.o_lora_rank / 2U;
            for (auto& s : m.plan.steps) {
                if (s.layer < 0 || (s.op != Op::q_b && s.op != Op::o_a && s.op != Op::o_b)) continue;
                const auto& name = s.weights[0];
                if (!ds41::trellis_class_enabled(m.trellis_classes, name)) continue;
                auto& ta = m.trellis_attn[static_cast<std::size_t>(s.layer)];
                for (std::uint32_t r = first_rank; r < first_rank + ranks; ++r) {
                    const char* cls = s.op == Op::q_b ? "q_b" : s.op == Op::o_a ? "o_a" : "o_b";
                    const ds41::TrellisSite* last = nullptr;
                    if (s.op == Op::q_b) {
                        ta.q_b.push_back(last = prepare(name, {ds41::TrellisSlice::Kind::rows, r * q_rows, q_rows}));
                    } else if (s.op == Op::o_b) {
                        ta.o_b.push_back(last = prepare(name, {ds41::TrellisSlice::Kind::columns, r * o_half, o_half}));
                    } else {
                        for (std::uint32_t g = r * (c.o_groups / 2U); g < (r + 1U) * (c.o_groups / 2U); ++g)
                            ta.o_a.push_back(last = &m.trellis->prepare(*m.trellis_pack, *ds41::trellis_pack_name(name, static_cast<int>(g))));
                    }
                    s.identity = ds41::trellis_step_identity(last->bits, cls);
                }
            }
        }
        m.trellis->reserve(m.stream, m.row_capacity);
        if (const int mode = ds41::trellis_oa_group_mode(); mode != 0)  // default on (=0: the per-group calls below)
            for (const auto& ta : m.trellis_attn)
                if (!ta.o_a.empty()) {
                    m.trellis_oa = std::make_unique<ds41::TrellisGroupRunner>(ta.o_a, mode, m.stream);
                    std::fprintf(stderr, "ds41 trellis: %s\n", m.trellis_oa->describe().c_str());
                    break;
                }
        m.fixed_bytes += m.trellis->device_bytes();
        const char* tp_env = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_SHEXP_TP");
        m.trellis_announced = m.trellis->announced_identity(m.trellis_classes, tp_env != nullptr && *tp_env == '1');
        m.trellis_library = m.trellis->library_workspace_bytes() + (m.trellis_oa ? m.trellis_oa->library_workspace_bytes() : 0U);
        m.trellis_device = m.trellis->device_bytes() + m.trellis->staging_bytes() + (m.trellis_oa ? m.trellis_oa->staging_bytes() : 0U);
        // A trellis shared expert on the overlap queue needs that queue's own workspace (enqueue on an unreserved stream
        // throws; split-K counters are per stream). Opt-in memory outside footprint(): reported at admission below.
        if (m.shared_stream != nullptr &&
            std::any_of(m.plan.steps.begin(), m.plan.steps.end(), [&](const auto& ps) {
                return ps.op == Op::shared_expert && !ps.weights.empty() && m.trellis_site(ps.weights[0]) != nullptr;
            })) {
            const auto before = m.trellis->staging_bytes() + m.trellis->library_workspace_bytes();
            m.trellis->reserve(m.shared_stream, m.row_capacity);
            m.shared_stream_trellis = true;
            m.shared_stream_bytes = m.trellis->staging_bytes() + m.trellis->library_workspace_bytes() - before;
        }
    }
    if (!m.trellis_replaced.empty()) {
        // STRIX_DS41_TRELLIS_PREFILL=1: every tensor the load skipped has its prepared sites (whole, or every rank slice
        // this process computes), else a step would read a weight that is not there; the device prefill binds the same
        auto bound = std::make_shared<ds41::PrefillTrellis>();
        bound->context = m.trellis.get();
        bound->replaced = m.trellis_replaced;
        bound->attn.assign(c.num_hidden_layers, {});
        for (const auto& s : m.plan.steps)
            for (const auto& w : s.weights) {
                if (!m.trellis_replaced.contains(w)) continue;
                bool ok = false;
                if (s.layer >= 0 && (s.op == Op::q_b || s.op == Op::o_a || s.op == Op::o_b) && !m.trellis_attn.empty()) {
                    const auto l = static_cast<std::size_t>(s.layer);
                    const auto& ta = m.trellis_attn.at(l);
                    auto& pa = bound->attn.at(l);
                    if (s.op == Op::q_b) {
                        pa.q_b = ta.q_b;
                        ok = ta.q_b.size() == 2U;
                    } else if (s.op == Op::o_a) {
                        pa.o_a = ta.o_a;
                        ok = ta.o_a.size() == c.o_groups;
                    } else {
                        pa.o_b = ta.o_b;
                        ok = ta.o_b.size() == 2U;
                    }
                } else if (s.op == Op::head) {
                    bound->head = m.trellis_head;
                    ok = m.trellis_head.size() == (m.distributed() ? 1U : 2U);
                } else if (const auto* site = m.trellis_site(w); site != nullptr && !m.shexp_tp) {
                    bound->whole[w] = site;
                    ok = true;
                }
                if (!ok)
                    throw std::logic_error("deepseek41 batch forward: STRIX_DS41_TRELLIS_PREFILL: " + w +
                                           " has no Q8_0 copy and no prepared trellis site");
            }
        m.prefill_trellis = std::move(bound);
        std::fprintf(stderr, "deepseek41 batch forward: trellis prefill binding (draft): %zu tensors without a Q8_0 copy, %.3f GiB not loaded\n",
                     m.trellis_replaced.size(), static_cast<double>(m.trellis_replaced_bytes) / 1073741824.0);
    }
    m.shexp_tp = !m.trellis_shexp_tp.empty();
    m.half_sum_add = ::strix::envcfg::flag("STRIX_DS41_HALF_SUM_ADD", false, EnvFlagMatch::exact);
    ds41::trellis_shared_grouped_admit(m.shexp_tp, !m.trellis_shared_halves.empty());
    {  // STRIX_DS41_SHARED_DOWN_FUSED: inventory of every shared down site + startup probe, before any capture
        std::vector<const ds41::TrellisSite*> downs;
        std::size_t shared_layers = 0;
        for (const auto& s : m.plan.steps) {
            if (s.op != Op::shared_expert) continue;
            ++shared_layers;
            if (const auto* d = m.trellis_site(s.weights[2])) downs.push_back(d);
        }
        ds41::trellis_shared_down_fused_admit(downs, shared_layers, m.shexp_tp, BatchForward::configured_row_limit());
    }
    if (const char* t = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_SHEXP_TP"); t != nullptr && *t == '1' && !m.shexp_tp)
        throw std::invalid_argument("deepseek41 batch forward: STRIX_DS41_SHEXP_TP=1 needs STRIX_DS41_TRELLIS with the shexp class");
    // P1-1: shexp_tp + expert_tp is supported simultaneously: each rank folds its own routed
    // K-half partials P_r into half_own, adds its shared-expert half S_r in place, exchanges
    // (S_r + P_r) over the wire with 0 extra bytes, and finishes with (S_0 + P_0) + (S_1 + P_1).
    if (options.engram_direct_io) {
        bool has_engram_layer = false;
        for (const auto l : m.model.engram.layer_ids)
            if (l >= options.first_layer && l < options.layers) has_engram_layer = true;
        if (has_engram_layer) {
            std::vector<ds41::EngramTable> tables;
            for (const auto l : m.model.engram.layer_ids) {
                const auto* t = m.tensors.at("blk." + std::to_string(l) + ".engram_embd.weight");
                tables.push_back({t->absolute_offset, t->byte_size / 264U});
            }
            // Defer EngramRowReader (and its dynamic free-RAM payload cache) until first use, after KV caches,
            // decode scratch, routed expert banks (rot-lut / k2 / native), CohortDspark, and DevicePrefill allocate.
            m.engram_reader_lazy = std::make_shared<ds41::LazyEngramRowReader>(
                gguf, std::move(tables), ds41::engram_reader_threads(64U), true);  // 64 on the pair since P15
        }
    }

    namespace attn = ds41::attn;
    m.roles = attn::released_plan();
    m.state_uses = batch_layer_state_uses(m.model, options);
    const std::size_t W = m.row_capacity;
    std::uint32_t source_ratio = 0;
    for (std::uint32_t l = 0; l < options.layers; ++l) {
        const auto& r = m.roles[l];
        if (r.owns_kv) m.max_count = std::max<std::size_t>(m.max_count, options.max_positions / r.ratio + 1U);
        if (r.candidate_source) source_ratio = r.ratio;
    }
    m.slots.resize(options.slots);
    for (auto& s : m.slots) {
        for (std::uint32_t l = 0; l < options.layers; ++l) {
            const auto& r = m.roles[l];
            const auto& u = m.state_uses[l];
            Impl::LayerState L;
            if (u.ring) {
                L.ring = Dev<std::uint8_t>(std::size_t{AttentionHost::ring_capacity} * attn::kWindowEntryBytes);
                m.state_bytes += L.ring.bytes();
            }
            if (u.kv && options.pool_positions == 0U) {
                const std::size_t entries = options.max_positions / r.ratio + 1U;
                L.kv_cache = Dev<std::uint8_t>(entries * attn::kKvEntryBytes);
                L.idx_cache = Dev<std::uint8_t>(entries * attn::kIdxEntryBytes);
                L.kv = L.kv_cache.p;
                L.idx = L.idx_cache.p;
                L.kv_bytes = L.kv_cache.bytes();
                L.idx_bytes = L.idx_cache.bytes();
                m.state_bytes += L.kv_cache.bytes() + L.idx_cache.bytes();
            }
            if (u.compressor) {
                for (int k = 0; k < 2; ++k) {
                    L.carry[k] = Dev<float>(2U * attn::kHeadDim);
                    L.carry_valid[k] = Dev<std::uint32_t>(1);
                    m.state_bytes += L.carry[k].bytes() + L.carry_valid[k].bytes();
                }
            }
            s.layers.push_back(std::move(L));
        }
        s.hasher = std::make_unique<ds41::EngramHasher>(m.model.engram);
        s.capacity = options.pool_positions == 0U ? options.max_positions : 0U;
        m.zero_slot(s);
    }
    m.state_bytes /= options.slots;
    if (options.pool_positions != 0U) {  // the shared arenas (a reservation zeroes its range)
        const std::uint64_t units = pool_units(options);
        m.pool_free[0] = units;
        m.kv_arena.resize(options.layers);
        m.idx_arena.resize(options.layers);
        for (std::uint32_t l = 0; l < options.layers; ++l)
            if (m.state_uses[l].kv && m.roles[l].owns_kv) {
                m.kv_arena[l] = Dev<std::uint8_t>(units / m.roles[l].ratio * attn::kKvEntryBytes);
                m.idx_arena[l] = Dev<std::uint8_t>(units / m.roles[l].ratio * attn::kIdxEntryBytes);
            }
    }
    m.scratch.resize(options.layers);
    for (std::uint32_t l = 0; l < options.layers; ++l)
        if (m.state_uses[l].topk) {
            m.scratch[l].idx = m.track<std::uint32_t>(W * attn::kTopK);
            m.scratch[l].idx_count = m.track<std::uint32_t>(W);
            check(hipMemsetAsync(m.scratch[l].idx.p, 0, m.scratch[l].idx.bytes(), m.stream), "top-k");
            check(hipMemsetAsync(m.scratch[l].idx_count.p, 0, m.scratch[l].idx_count.bytes(), m.stream), "top-k");
        }
    m.ckv.resize(options.layers);
    m.cscore.resize(options.layers);
    for (std::uint32_t l = 0; l < options.layers; ++l)
        if (m.state_uses[l].compressor) {
            m.ckv[l] = m.track<float>(W * attn::kHeadDim);
            m.cscore[l] = m.track<float>(W * attn::kHeadDim);
        }
    {   // blocks of the longest row (one bit each)
        const std::size_t blocks = source_ratio != 0U ? (options.max_positions / source_ratio + attn::kCandBlockSize) / attn::kCandBlockSize
                                                      : (m.max_count + attn::kCandBlockSize) / attn::kCandBlockSize;
        m.cand_words = attn::hip::candidate_words(blocks, 1U);
    }
    m.candidates = m.track<std::uint32_t>(W * m.cand_words);
    check(hipMemsetAsync(m.candidates.p, 0, m.candidates.bytes(), m.stream), "candidates");
    m.index_scores = m.track<float>(W * m.max_count);
    m.select_keys = m.track<std::uint32_t>(W * m.max_count);
    m.iq = m.track<float>(W * attn::kIdxHeads * attn::kIdxDim);
    m.iw = m.track<float>(W * attn::kIdxHeads);
    m.index_qprep = m.track<std::uint8_t>(W * attn::hip::kIdxPrepBytes);
    m.attn_tickets = m.track<std::uint32_t>(W * attn::hip::kAttnGroupCount);
    check(hipMemsetAsync(m.attn_tickets.p, 0, m.attn_tickets.bytes(), m.stream), "attention tickets");
    m.router_tickets = m.track<std::uint32_t>(1);
    check(hipMemsetAsync(m.router_tickets.p, 0, m.router_tickets.bytes(), m.stream), "router tickets");
    m.attn_partial = m.track<float>(W * attn::kHeads * attn::kMaxChunks * (2U + attn::kHeadDim));
    m.pos64 = m.track<std::uint64_t>(W);
    m.rope_rows = m.track<attn::RopeRow>(3U * W);
    const std::size_t H = c.hidden_size, hc = c.hc_mult, I = c.moe_intermediate_size, K = c.num_experts_per_tok;
    m.streams[0] = m.track<float>(W * hc * H);
    m.streams[1] = m.track<float>(W * hc * H);
    if (options.capture_main_hidden) {
        if (options.layers < 4U || options.first_layer > options.layers - 3U)
            throw std::invalid_argument("deepseek41 batch forward: capture_main_hidden needs layers [layers - 3, layers)");
        for (auto& cap : m.capture) cap = m.track<float>(W * hc * H);
    }
    m.x = m.track<float>(W * H);
    m.qr = m.track<float>(W * c.q_lora_rank);
    m.q = m.track<float>(W * c.num_attention_heads * c.head_dim);
    m.kv = m.track<float>(W * c.head_dim);
    m.o = m.track<float>(W * c.num_attention_heads * c.head_dim);
    m.o_low = m.track<float>(W * c.o_groups * c.o_lora_rank);
    m.y = m.track<float>(W * H);
    m.shared = m.track<float>(W * H);
    if (m.trellis) {
        m.tr_gate = m.track<float>(W * I);
        m.tr_up = m.track<float>(W * I);
        m.tr_act = m.track<float>(W * I);
        if (m.shexp_tp) m.tr_p1 = m.track<float>(W * H);  // rank 1 partial (one process); also allocated in world 2 (footprint)
    }
    m.raw = m.track<float>(W * K * H);
    m.low = m.track<float>(W * H);
    m.high = m.track<float>(W * H);
    m.h = m.track<float>(W * H);
    m.logits = m.track<float>(W * c.vocab_size);
    if (options.sampling) {
        if (m.distributed()) {
            const std::size_t packed = W * ((std::size_t{c.vocab_size} + 1U) / 2U);
            m.sample_tx = m.track<float>(packed);
            m.sample_rx = m.track<float>(packed);
        }
        if (options.rank == 0U) {
            m.device_sampler = std::make_unique<HipTokenSamplerDevice>(c.vocab_size, max_rows);
            m.workspace += HipTokenSamplerDevice::scratch_bytes(c.vocab_size, max_rows);
        }
    }
    if (hybrid_overlay.on()) {
        // Routed expert replacement (rot-lut275 / rot-lut325, uniform or intra-layer mixed gate/up vs down):
        // replaced layers skipped their incumbent _exps.weight tensors above (0 B double residency).
        m.routed_rot_lut.load(hybrid_overlay, routed_plan, options.first_layer, options.layers, c.hidden_size,
                              c.moe_intermediate_size, c.n_routed_experts, m.expert_first, m.expert_end,
                              options.world, options.rank, m.expert_tp, static_cast<unsigned>(W),
                              c.num_experts_per_tok, hybrid_regime, std::cerr);
        if (m.routed_rot_lut.active()) {
            m.reuse_rot_lut_routes = strix::envcfg::flag("STRIX_DS41_ROT_LUT_REUSE_ROUTES", false);
            if (m.reuse_rot_lut_routes)
                std::fprintf(stderr, "deepseek41 batch rot-lut: untiled/BM64 route reuse requested, expert base %u\n", m.expert_first);
            std::uint64_t replaced_expert_bytes = 0U;
            for (auto& s : m.plan.steps) {
                if (s.op == Op::routed_experts && s.layer >= 0 && m.routed_rot_lut.replaces(static_cast<unsigned>(s.layer))) {
                    const unsigned l = static_cast<unsigned>(s.layer);
                    for (const auto& w : s.weights)
                        if (m.weights.contains(w))
                            throw std::logic_error("deepseek41 batch forward: double residency on replaced routed tensor " + w);
                    s.identity = std::string(ds41::hybrid_rot_lut::routed_identity(m.routed_rot_lut.layer_widths(l)));
                    replaced_expert_bytes += m.routed_rot_lut.layer_expert_bytes(l);
                }
            }
            const std::uint32_t active_layers = std::max<std::uint32_t>(options.layers - options.first_layer, 1U);
            m.expert_bytes += replaced_expert_bytes / active_layers;
            std::fprintf(stderr, "deepseek41 batch forward: routed rot-lut on (%s, %u/%u layers replaced, %s, %.3f GiB banks + %.2f MiB ws; incumbent banks skipped)\n",
                         hybrid_overlay.summary().tag.c_str(), m.routed_rot_lut.loaded_layers(), active_layers,
                         m.expert_tp ? "expert-tp" : "expert-parallel",
                         static_cast<double>(m.routed_rot_lut.bank_bytes()) / 1073741824.0,
                         static_cast<double>(m.routed_rot_lut.workspace_bytes()) / 1048576.0);
        }
        if (m.hybrid.on()) {
            m.hybrid_dense6_max_rows = batch_dense6_max_rows_from_env();
            std::string linear_names;
            for (auto& step : m.plan.steps) {
                if (step.op != Op::q_a && step.op != Op::kv && step.op != Op::shared_expert) continue;
                if (!m.hybrid.matrix(step.weights[0])) continue;
                if (step.op == Op::shared_expert) {
                    if (!m.hybrid_scratch.p) m.hybrid_scratch = Dev<float>(2U * W * I);
                }
                step.identity = "ds41-rot-lut6-integer-v1:" + m.hybrid.tag();
                linear_names += ":" + step.weights[0];
            }
            if (!linear_names.empty()) {
                m.hybrid_linear_identity = ";ds41-rot-lut6-integer-v1=" + m.hybrid.content_hex() +
                                           ":max_rows=" + std::to_string(m.hybrid_dense6_max_rows) +
                                           linear_names;
                std::cerr << "deepseek41 batch forward: " << m.hybrid_linear_identity << '\n';
            }
        }
        if (!m.hybrid_head.empty()) {
            for (auto& s : m.plan.steps)
                if (s.op == Op::head) s.identity = "hybrid:" + m.hybrid.tag() + ":head";
            std::fprintf(stderr, "deepseek41 batch forward: hybrid rot-lut head on (%s, %zu vocabulary slice(s), +%.3f GiB "
                                 "resident next to the model's head)\n",
                         m.hybrid.tag().c_str(), m.hybrid_head.size(), static_cast<double>(m.hybrid.device_bytes()) / 1073741824.0);
        }
    }
    if (!k2_pack.empty()) {
        ds41::k2::require_source_revision(k2_pack, gguf);
        ds41::k2::Experts::Options ko;
        ko.pack = k2_pack;
        ko.first_layer = options.first_layer;
        ko.layers = options.layers;
        ko.geometry = k2_geometry(m.model);
        ko.top_k = static_cast<std::uint32_t>(c.num_experts_per_tok);
        ko.max_rows = static_cast<std::uint32_t>(W);
        if (m.distributed()) {  // expert parallel (k2_pack_for refused expert TP): this rank's whole experts
            if (m.expert_tp) throw std::logic_error("deepseek41 batch forward: K2 experts with expert TP");
            ko.ranks = options.world;
            ko.expert_first = m.expert_first;
            ko.expert_end = m.expert_end;
        }
        m.k2.load(ko);
        for (auto& s : m.plan.steps)
            if (s.op == Op::routed_experts && s.layer >= 0 && m.k2.replaces(static_cast<std::uint32_t>(s.layer))) {
                for (const auto& w : s.weights)
                    if (m.weights.contains(w))
                        throw std::logic_error("deepseek41 batch forward: double residency on replaced routed tensor " + w);
                s.identity = m.k2.identity();
            }
    }
    // One physical `head_rows` buffer serves either a bound hybrid head or trellis HEADOUT (never both).
    const bool hybrid_head_on = !m.hybrid_head.empty();
    if (hybrid_head_on || m.headout) {
        const std::size_t slices = hybrid_head_on ? m.hybrid_head.size() : m.trellis_head.size();
        const std::uint32_t slice_count =
            hybrid_head_on ? m.hybrid_head.front().first.count : m.trellis_head.front().first.count;
        m.head_rows = Dev<float>(slices * W * slice_count);
        const std::uint64_t head_rows_bytes = std::uint64_t{m.head_rows.n} * sizeof(float);
        m.hybrid_head_rows_bytes = ds41::extra_hybrid_head_rows_bytes(
            hybrid_head_on, m.headout, static_cast<std::uint32_t>(slices), static_cast<std::uint32_t>(W), slice_count);
        if (m.headout) m.trellis_device += head_rows_bytes;
    }
    const std::size_t cols = m.model.engram.rows_per_token();
    m.erows = m.track<std::uint8_t>(std::size_t{m.model.engram.layer_ids.size()} * W * cols * 264U);
    m.erows_pinned = Pinned<std::uint8_t>(m.erows.n);
    m.token_pinned = Pinned<std::uint32_t>(W);
    m.pos_pinned = Pinned<std::uint32_t>(W);
    m.pos64_pinned = Pinned<std::uint64_t>(W);
    m.rope_pinned = Pinned<attn::RopeRow>(3U * W);
    m.emb = m.track<float>(W * cols * 256U);
    m.ekv = m.track<float>(W * H * (hc + 1U));
    if (options.world == 2U) {  // the exchanged halves of ds41::engram_tp() (R <= 8)
        m.ekv_tx = m.track<float>(std::min<std::size_t>(W, 8U) * H * (hc + 1U) / 2U);
        m.ekv_rx = m.track<float>(std::min<std::size_t>(W, 8U) * H * (hc + 1U) / 2U);
    }
    m.scores = m.track<float>(W * c.n_routed_experts);
    m.route_w = m.track<float>(W * K);
    m.ids = m.track<std::uint32_t>(W * K);
    m.image_row = m.track<std::uint8_t>(W);
    check(hipMemsetAsync(m.image_row.p, 0, W, m.stream), "image rows");
    m.token = m.track<std::uint32_t>(W);
    m.pos = m.track<std::uint32_t>(W);
    m.mix_attn = m.track<ds41::HcMix>(W);
    m.mix_ffn = m.track<ds41::HcMix>(W);
    m.mix_partial = m.track<float>(ds41::hc_mix_partial_floats(static_cast<std::uint32_t>(W), static_cast<std::uint32_t>(H)));
    m.hc_counters = m.track<std::uint32_t>(ds41::hc_site_counter_count(static_cast<std::uint32_t>(W)));
    check(hipMemsetAsync(m.hc_counters.p, 0, m.hc_counters.n * 4U, m.stream), "hc site counters");
    const std::size_t site_width = std::max<std::size_t>({H, c.q_lora_rank, std::size_t{c.num_attention_heads} * c.head_dim,
                                                          std::size_t{c.o_groups} * c.o_lora_rank});
    m.site_codes = m.track<std::int8_t>(W * site_width);
    m.o_codes = m.track<std::int8_t>(W * c.num_attention_heads * c.head_dim);
    m.o_deltas = m.track<float>(W * c.num_attention_heads * c.head_dim / 32U);
    m.o_sums = m.track<std::int32_t>(W * c.num_attention_heads * c.head_dim / 32U);
    m.site_deltas = m.track<float>(W * site_width / 32U);
    m.site_sums = m.track<std::int32_t>(W * site_width / 32U);
    m.codes = m.track<std::int8_t>(W * H);
    m.deltas = m.track<float>(W * H / 32U);
    m.sums = m.track<std::int32_t>(W * H / 32U);
    m.act_codes = m.track<std::int8_t>(W * K * I);
    m.act_deltas = m.track<float>(W * K * I / 32U);
    m.act_sums = m.track<std::int32_t>(W * K * I / 32U);
    m.sh_act_codes = m.track<std::int8_t>(W * I);
    m.sh_act_deltas = m.track<float>(W * I / 32U);
    m.sh_act_sums = m.track<std::int32_t>(W * I / 32U);
    std::uint32_t partial_blocks = 0;
    for (std::uint32_t r = 0; r < 2U; ++r)
        partial_blocks = std::max(partial_blocks, ds41::argmax_partial_blocks(ds41::vocab_slice(c.vocab_size, 2U, r).count));
    m.partial = m.track<ds41::ArgmaxCandidate>(W * partial_blocks);
    m.cand0 = m.track<ds41::ArgmaxCandidate>(W);
    m.cand1 = m.track<ds41::ArgmaxCandidate>(W);
    m.best = m.track<ds41::ArgmaxCandidate>(W);
    m.cand_own = m.track<ds41::ArgmaxCandidate>(W);
    m.cand_other = m.track<ds41::ArgmaxCandidate>(W);
    m.best_pinned = Pinned<ds41::ArgmaxCandidate>(W);
    m.score_own = m.track<LogprobPartial>(W);
    m.score_other = m.track<LogprobPartial>(W);
    m.score_pinned = Pinned<LogprobPartial>(std::size_t{2} * W);
    m.half_own = m.track<float>(W * H);
    m.half_other = m.track<float>(W * H);
    if (m.distributed()) {
        // overlap by default (measured: the shared expert fills the half-sum window, N8 -4.8 %, same bits, as
        // DeviceForward's EP_OVERLAP); STRIX_DS41_BATCH_SHARED=off (or 0) = before the routed experts, split = split
        const char* v = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_BATCH_SHARED");
        const std::string mode = v ? v : "overlap";
        m.shared_mode = mode == "overlap" ? 1 : mode == "split" ? 2 : 0;
        if (m.shared_mode == 2 && (I % 64U != 0U || H % 2U != 0U)) throw std::invalid_argument("deepseek41 batch forward: shared split geometry");
        if (m.shared_mode == 2)
            for (const auto& s : m.plan.steps)
                if (s.op == Op::shared_expert && m.trellis_site(s.weights[0]) != nullptr)
                    throw std::invalid_argument("deepseek41 batch forward: the trellis shared expert is replicated (no STRIX_DS41_BATCH_SHARED=split)");
        // Production defaults: BATCH_PREFETCH 24 MB with PREFETCH_SIDE on (=0 turns each off; SIDE=0 is the slower main-stream form)
        {
            const char* pf = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_BATCH_PREFETCH");
            m.prefetch_bytes = strix::ds41::prefetch_bytes(pf, strix::ds41::PrefetchPath::batch);
        }
        if (const char* side = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_PREFETCH_SIDE"); m.prefetch_bytes && !(side && *side == '0')) {
            int least = 0, greatest = 0;
            check(hipDeviceGetStreamPriorityRange(&least, &greatest), "stream priorities");
            check(hipStreamCreateWithPriority(&m.prefetch_stream, hipStreamNonBlocking, least), "prefetch stream");
            check(hipEventCreateWithFlags(&m.prefetch_ready, hipEventDisableTiming), "prefetch event");
            const char* row = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_PREFETCH_ROW_MB");
            m.prefetch_row_bytes = (row && *row ? std::strtoull(row, nullptr, 10) : 3U) << 20U;
        }
    }
    if (m.shared_stream != nullptr) {
        // The overlap runs the replicated shared expert before the routed experts: shared_mode 0 without shexp-tp
        // (world 1; world 2 only with STRIX_DS41_BATCH_SHARED=off, the default there hides it in the half-sum exchange).
        const bool admitted = m.shared_mode == 0 && !m.shexp_tp;
        if (admitted) {
            std::fprintf(stderr, "ds41 shared overlap: active rank=%u world=%u shared_mode=%d shexp_tp=%d trellis_bytes=%llu\n",
                         options.rank, options.world, m.shared_mode, m.shexp_tp ? 1 : 0,
                         static_cast<unsigned long long>(m.shared_stream_bytes));
        } else {
            profile::record_decline({"ds41-shared-overlap", "active", "inactive",
                profile::DeclineOrigin::load, "",
                "requires shared_mode==0 without shexp_tp"}, std::cerr);
        }
        if (!admitted) {
            if (m.shared_stream_trellis) m.trellis->release(m.shared_stream);
            check(hipStreamDestroy(m.shared_stream), "shared overlap stream");
            check(hipEventDestroy(m.shared_fork), "shared overlap fork event");
            check(hipEventDestroy(m.shared_join), "shared overlap join event");
            m.shared_stream = nullptr;
            m.shared_fork = m.shared_join = nullptr;
            m.shared_stream_trellis = false;
            m.shared_stream_bytes = 0;
        }
    }
    if (const char* pq = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_PROBE_HW_QUEUES"); pq != nullptr && *pq == '1') {
        hipStream_t probe_streams[3]{m.stream, nullptr, nullptr};
        std::size_t n_probe_streams = 1U;
        if (m.shared_stream != nullptr) probe_streams[n_probe_streams++] = m.shared_stream;
        if (m.prefetch_stream != nullptr) probe_streams[n_probe_streams++] = m.prefetch_stream;
        const auto rep = strix::hip::core::probe_streams_concurrent(probe_streams, n_probe_streams);
        std::fprintf(stderr, "%s\n", rep.summary().c_str());
    }
    // also STRIX_DS41_BATCH_ENGRAM_ASYNC=1 (ds41/batch-perf cd5e640, the same per-layer reads on a host thread)
    const bool engram_async = strix::envcfg::flag("STRIX_DS41_ENGRAM_ASYNC", true);
    const bool batch_engram_async = strix::envcfg::flag("STRIX_DS41_BATCH_ENGRAM_ASYNC", true);
    m.engram_async = engram_async && batch_engram_async;
    // P13 defaults (after P12): HC_SITE, QA_KV, ENGRAM_ASYNC and COMPRESS_RING on, =0 turns each off.
    m.compress_ring = strix::envcfg::flag("STRIX_DS41_COMPRESS_RING", true);
    m.never = Dev<std::uint32_t>(1);
    {
        const std::size_t n = W * K + 1U;
        m.built.experts = m.track<std::uint32_t>(n);
        m.built.begins = m.track<std::uint32_t>(n);
        m.built.rows = m.track<std::uint32_t>(n);
        m.built.slots = m.track<std::uint32_t>(n);
        m.built.order = m.track<std::uint32_t>(n);
        m.built.low_counts = m.track<std::uint32_t>(n);
        m.built.counts = m.track<std::uint32_t>(2U * std::max<std::uint32_t>(options.layers, 1U));  // [layer][2], one download per step
    }
    m.counts_pinned = Pinned<std::uint32_t>(2U * std::max<std::uint32_t>(options.layers, 1U));
    for (std::uint32_t r = 1; r <= W; ++r) {  // the shared expert as expert 0 of a one-expert window of r rows
        const auto routes = ds41::build_window_routes(std::vector<std::uint32_t>(r, 0U), r, 1U, 1U);
        Impl::SharedRoutes s;
        s.experts = Dev<std::uint32_t>(routes.experts.size());
        s.begins = Dev<std::uint32_t>(routes.begins.size());
        s.rows = Dev<std::uint32_t>(routes.rows.size());
        s.slots = Dev<std::uint32_t>(routes.slots.size());
        s.experts.upload(routes.experts, m.stream);
        s.begins.upload(routes.begins, m.stream);
        s.rows.upload(routes.rows, m.stream);
        s.slots.upload(routes.slots, m.stream);
        check(hipStreamSynchronize(m.stream), "shared routes");  // the uploads read the temporaries
        s.count = static_cast<std::uint32_t>(routes.experts.size());
        s.max_rows = routes.max_rows;
        m.shared_routes.emplace(r, std::move(s));
    }
    if (options.slice_logits || options.gather_logits)
        m.logits_host.assign(std::size_t{W} * (options.gather_logits ? c.vocab_size : m.head_slice.count), 0.0F);
    check(hipStreamSynchronize(m.stream), "setup");
    // Opt-in screened greedy LM head (Q8_0 x FP32, not bit-exact with incumbent Q8_0 x A8).
    // Sampling capacity can coexist with screening. Each forward checks actual logit demand.
    if (!m.distributed() && !options.gather_logits && !options.slice_logits &&
        m.hybrid_head.empty() && m.trellis_head.empty() &&
        m.head_slice.first == 0U && m.head_slice.count == c.vocab_size &&
        strix::envcfg::flag("STRIX_DS41_SCREENED_LM_HEAD", false) &&
        core::screened_head_plan::enabled()) {
        const auto tit = m.tensors.find("output.weight");
        const auto wit = m.weights.find("output.weight");
        if (tit != m.tensors.end() && wit != m.weights.end() && tit->second->ggml_type == 8U &&
            m.cb4.find("output.weight") == m.cb4.end() && m.uniform.find("output.weight") == m.uniform.end() &&
            c.hidden_size % 32U == 0U) {
            const std::size_t q8_stride = std::size_t{c.hidden_size / 32U} * 34U;
            const unsigned lanes = std::min<unsigned>(static_cast<unsigned>(W), core::screened_head_plan::kMaxLanes);
            auto sc = std::make_unique<core::hip_screened_head::ResidentScreen>(
                wit->second.p, q8_stride, c.vocab_size, c.hidden_size, 0.0F, m.stream,
                core::screened_head_plan::kQ8PlaneBits, lanes, core::tiered_head::Order::dense16);
            if (sc && sc->usable()) {
                HipGreedyRowsReply* host = nullptr;
                check(hipHostMalloc(reinterpret_cast<void**>(&host), sizeof(HipGreedyRowsReply) * lanes,
                                    hipHostMallocMapped), "screened head replies");
                m.screened_reply_host.reset(host);
                check(hipHostGetDevicePointer(reinterpret_cast<void**>(&m.screened_reply_dev), host, 0),
                      "screened head replies");
                m.screened_head = std::move(sc);
                m.workspace += m.screened_head->device_bytes();
                std::fprintf(stderr,
                             "deepseek41 batch forward: screened LM head active (Q8_0 x FP32, not bit-exact with incumbent Q8_0 x A8; bits=%u lanes=%u device_MiB=%.1f)\n",
                             m.screened_head->plane_bits(), lanes,
                             static_cast<double>(m.screened_head->device_bytes()) / 1048576.0);
            }
        }
    }
    if (!m.screened_head && strix::envcfg::flag("STRIX_DS41_SCREENED_LM_HEAD", false)) {
        const char* reason = m.distributed() ? "requires single rank"
            : options.gather_logits || options.slice_logits ? "host logit reads enabled"
            : "requires an enabled, supported resident Q8_0 output head";
        profile::record_decline({"ds41-screened-lm-head", "screened", "dense",
                                 profile::DeclineOrigin::load, "", reason}, std::cerr);
    }
    const auto expected_trellis = trellis_bytes_for(m.model, m.plan, options);
    const auto expected_hybrid = hybrid_bytes_for(m.model, options, expected_trellis.head_rows != 0U, hybrid_overlay, &routed_plan);
    const bool hybrid_head_ok = m.hybrid.on()
                                    ? (m.hybrid.device_bytes() + m.hybrid_scratch.n * sizeof(float) + m.hybrid_head_rows_bytes == expected_hybrid.device + expected_hybrid.head_rows)
                                    : (m.hybrid_head_rows_bytes == 0U);
    const bool hybrid_ok = hybrid_head_ok && m.routed_rot_lut.device_bytes() == expected_hybrid.routed &&
                           m.k2.device_bytes() + m.k2.workspace_bytes() == expected_hybrid.k2;
    const bool packed_head = m.cb4.contains("output.weight") || m.uniform.contains("output.weight");
    const std::uint64_t expected_screened =
        screened_head_bytes_for(m.model, options, !m.hybrid_head.empty(), !m.trellis_head.empty(), packed_head);
    const std::uint64_t actual_screened = m.screened_head ? m.screened_head->device_bytes() : 0U;
    const bool workspace_ok =
        m.workspace - actual_screened == base_workspace_bytes_for(m.model, options) &&
        (!m.screened_head || actual_screened == expected_screened);
    if (!workspace_ok || m.state_bytes != slot_state_bytes(m.model, options) ||
        weight_bytes() + m.compact_saved != resident_weight_bytes(m.model, m.plan, options, &routed_plan, !m.hybrid_head.empty()) ||
        pool_bytes() != pool_bytes_for(m.model, options) || m.trellis_device != expected_trellis.total() || !hybrid_ok)
        throw std::logic_error("deepseek41 batch forward: footprint() disagrees with the allocations");
    if (m.routed_rot_lut.active())
        m.prefill_overlay = std::make_shared<strix::weight::hybrid_rot_lut::Overlay>(std::move(hybrid_overlay));
    m.control = Dev<std::uint8_t>(2U * control_bytes);
    if (m.distributed()) {
        {   // Each rank binds its own vocabulary slice of the hybrid head, and the cross-slice arg-max compares the two
            // halves: both ranks must run the same head (the same pack, or the model's own on both). Both ranks call
            // this, with or without a pack; a disagreement refuses the pair instead of serving mixed logits.
            strix::weight::hybrid_rot_lut::agree_head_identity(
                "deepseek41 batch forward", options.rank, hybrid_head_identity(),
                [&](std::span<const std::byte> out, std::span<std::byte> in) {
                    options.communicator->exchange_host(
                        out, in, dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), 0x6879686dU, 0U});
                });
        }
        const bool requested = strix::ds41::engram_from_lead_default();
        // Use the maximum admitted step, independent of projection TP admission.
        // No new workspace: if either scratch/transport is too small, both read locally.
        m.engram_from_lead = options.communicator->agree_exchange(
            requested && m.engram_async && m.has_engram_reader(),
            W * m.model.engram.rows_per_token() * 264U, m.half_other.bytes(),
            dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), 0x6567726dU, 0U});
        const bool requested_channel =
            ds41::decode_xport_choice(::strix::envcfg::lookup_unrecorded(ds41::decode_xport_lever.env.data())).on;
        // Both ranks in this process (the replica executor's in-process pair): no device-waited Channel, the
        // communicator carries the exchange (dist::Transport::in_process). Same arithmetic and canonical order.
        const bool in_process = options.communicator->transport().in_process();
        const bool channel = requested_channel && !in_process;
        if (requested_channel && in_process)
            profile::record_decline({std::string(ds41::decode_xport_lever.name), "channel", "communicator",
                profile::DeclineOrigin::load, "",
                "both ranks in this process share one device (device-waited frames need a device per rank)"},
                std::cerr);
        m.decode_xport = options.communicator->agree_exchange(channel, 1U, 1U,
            dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), 0x64787074U, 0U});
        ds41::check_decode_xport_step(channel, m.decode_xport, options.slice_logits || options.gather_logits);
        // xport-decode-eager (src/xport/decode_eager.hpp): the decode Channel's frames on the transport's eager loop;
        // agreed by both ranks (the same move for the same frame), Channel route only.
        if (m.decode_xport) {
            const bool eager = xport::decode_eager_bytes(1U) != 0U;
            m.decode_eager = options.communicator->agree_exchange(eager, 1U, 1U,
                dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), 0x65616772U, 0U});
            // Size the decode Channel from step row capacity (min 1 MiB floor for R <= 51) and verify both ranks agree.
            const std::uint64_t local_cap = ds41::decode_channel_capacity_bytes(W, c.hidden_size);
            std::uint64_t peer_cap = 0;
            options.communicator->exchange_host(
                {reinterpret_cast<const std::byte*>(&local_cap), sizeof(local_cap)},
                {reinterpret_cast<std::byte*>(&peer_cap), sizeof(peer_cap)},
                dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), 0x64636170U, 0U});
            if (local_cap != peer_cap)
                throw std::runtime_error("deepseek41 batch forward: rank mismatch in decode channel capacity (" +
                                         std::to_string(local_cap) + " vs " + std::to_string(peer_cap) + ")");
            m.decode_channel_capacity = static_cast<std::size_t>(local_cap);
        }
        // STRIX_DS41_DECODE_WIRE=fp32|bf16|i8b64 (default FP32, BF16 from FAST, INT8 only under TURBO).
        // Prefer the process's resolved profile (from --profile / Effective); fall back to STRIX_PROFILE only if
        // Effective has not run yet (direct callers / tests).
        const auto resolve_decode_wire_tier = []() -> profile::Name {
            if (!pair_defaults::profile_json().empty()) return pair_defaults::profile_resolution().profile;
            const char* tier_raw = ::strix::envcfg::lookup_unrecorded("STRIX_PROFILE");
            return (tier_raw != nullptr && *tier_raw != '\0') ? profile::parse(tier_raw) : profile::Name::standard;
        };
        {
            const profile::Name tier = resolve_decode_wire_tier();
            const char* baseline_raw = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_BASELINE");
            const bool baseline =
                baseline_raw != nullptr && *baseline_raw != '\0' && std::string_view(baseline_raw) != "0";
            const auto local_fmt = batch_forward_detail::agree_decode_wire(
                ::strix::envcfg::lookup_unrecorded("STRIX_DS41_DECODE_WIRE"), tier, baseline,
                [&](std::uint32_t local_word) {
                    std::uint32_t peer_word = 0;
                    options.communicator->exchange_host(
                        {reinterpret_cast<const std::byte*>(&local_word), sizeof(local_word)},
                        {reinterpret_cast<std::byte*>(&peer_word), sizeof(peer_word)},
                        dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), 0x64776972U, 0U});
                    return peer_word;
                });
            if (local_fmt != xport::ExchangeFormat::f32) {
                if (!m.decode_xport)
                    throw std::invalid_argument("packed STRIX_DS41_DECODE_WIRE requires STRIX_DS41_DECODE_XPORT=channel (both ranks)");
                const char* ob_raw = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_OB_SPLIT");
                const std::uint32_t ob_k = (ob_raw != nullptr && *ob_raw != '\0')
                                               ? static_cast<std::uint32_t>(std::strtoul(ob_raw, nullptr, 10))
                                               : 1U;
                const std::byte local_ob_split{static_cast<unsigned char>(ob_k > 1U ? 1U : 0U)};
                std::byte peer_ob_split{};
                options.communicator->exchange_host({&local_ob_split, 1U}, {&peer_ob_split, 1U},
                    dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), 0x6f627370U, 0U});
                if (local_ob_split != std::byte{0} || peer_ob_split != std::byte{0})
                    throw std::invalid_argument("packed STRIX_DS41_DECODE_WIRE does not support STRIX_DS41_OB_SPLIT > 1");
            }
            m.decode_wire_fmt = local_fmt;
            if (m.decode_wire_fmt != xport::ExchangeFormat::f32)
                m.decode_pair_join = xport::hip::PackedPairJoin("ds41", m.decode_wire_fmt);
        }
        const auto requested_chunks = ::strix::envcfg::number<std::uint32_t>(
            "STRIX_DS41_HALF_SUM_CHUNKS", 1U, 1U, Impl::max_half_sum_chunks);
        if (m.decode_xport) {
            // Each chunk consumes a Channel slot and a message in the pair's sequence.
            const std::byte local_chunks{static_cast<unsigned char>(requested_chunks)};
            std::byte peer_chunks{};
            options.communicator->exchange_host({&local_chunks, 1U}, {&peer_chunks, 1U},
                dist::Tag{static_cast<std::uint32_t>(dist::TagKind::control), 0x68736368U, 0U});
            if (m.decode_wire_fmt != xport::ExchangeFormat::f32) {
                m.half_sum_chunks = 1U;
                if (requested_chunks != 1U)
                    std::fprintf(stderr,
                                 "ds41 decode half-sum chunks: requested=%u effective=1 (packed %s wire ignores HALF_SUM_CHUNKS)\n",
                                 requested_chunks, xport::exchange_format_name(m.decode_wire_fmt));
            } else {
                m.half_sum_chunks = local_chunks == peer_chunks ? requested_chunks : 1U;
                if (local_chunks != peer_chunks)
                    std::fprintf(stderr, "ds41 decode half-sum chunks: requested=%u effective=1 (peer requested=%u)\n",
                                 requested_chunks, static_cast<unsigned>(peer_chunks));
                else if (requested_chunks != 1U)
                    std::fprintf(stderr, "ds41 decode half-sum chunks: requested=%u effective=%u\n", requested_chunks,
                                 m.half_sum_chunks);
            }
        } else if (requested_chunks != 1U) {
            std::fprintf(stderr, "ds41 decode half-sum chunks: requested=%u effective=1 (requires decode Channel)\n",
                         requested_chunks);
        }
        if (requested_channel || m.decode_xport || m.decode_wire_fmt != xport::ExchangeFormat::f32)
            std::fprintf(stderr, "ds41 decode xport: requested=%s effective=%s eager=%s wire=%s cap=%zu\n",
                         ds41::decode_xport_name(requested_channel),
                         ds41::decode_xport_name(m.decode_xport), m.decode_eager ? "on" : "off",
                         xport::exchange_format_name(m.decode_wire_fmt), m.decode_channel_capacity);
        if (m.decode_xport && dist::hip_run_ahead_enabled()) {
            m.run_ahead.emplace();
            if (!m.logits_host.empty()) m.run_ahead_logits = Pinned<float>(m.logits_host.size());
        }
    } else {
        const profile::Name tier = [&]() -> profile::Name {
            if (!pair_defaults::profile_json().empty()) return pair_defaults::profile_resolution().profile;
            const char* tier_raw = ::strix::envcfg::lookup_unrecorded("STRIX_PROFILE");
            return (tier_raw != nullptr && *tier_raw != '\0') ? profile::parse(tier_raw) : profile::Name::standard;
        }();
        const char* baseline_raw = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_BASELINE");
        const bool baseline =
            baseline_raw != nullptr && *baseline_raw != '\0' && std::string_view(baseline_raw) != "0";
        (void)batch_forward_detail::parse_ds41_decode_wire(::strix::envcfg::lookup_unrecorded("STRIX_DS41_DECODE_WIRE"), tier, baseline);
    }
    // Local file reads can release uploads independently of transport run-ahead.
    if (m.engram_async && m.has_engram_reader() && (!m.engram_from_lead || options.rank == 0U))
        m.run_ahead_engram.emplace();
    // Dispatch keepalive (strix/device/dispatch_keepalive.hpp): the host enqueues a step far ahead of the device, so the
    // dependent dispatch after a long kernel would lose the doorbell state; run_step arms it while a step is in flight.
    // Scheduling only (an empty dispatch on a private stream): no kernel, byte or order of the step changes.
    {
        const auto keepalive = ::strix::device::HipDispatchKeepalive::policy();
        m.keepalive = ::strix::device::HipDispatchKeepalive::make(keepalive);
        std::fprintf(stderr, "ds41 %s\n", ::strix::device::keepalive_receipt(keepalive).c_str());
    }
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    if (!options.native_experts.empty()) {
        if (c.hidden_size != 5120 || c.moe_intermediate_size != 2304 ||
            c.n_routed_experts != 384 || c.num_experts_per_tok != 6)
            throw std::invalid_argument("native b17 requires DS41 Flash geometry");
        // Replace the conservative floor whenever every live deferred owner
        // (prefill scratch, and drafter when drafting) has been priced.
        const auto& pending = options.resident_pending;
        bool prefill_priced = false, drafter_priced = false;
        for (const auto& e : pending.entries) {
            if (e.owner == "device-prefill-scratch") prefill_priced = true;
            else if (e.owner == "drafter") drafter_priced = true;
        }
        const auto reserve_bytes = ::strix::tier::deferred_reserve(
            options.capture_main_hidden, prefill_priced, drafter_priced,
            pending.total(), std::uint64_t{3} << 30, uma_floor);
        m.native = std::make_unique<HipTierSite>(options.native_experts,
            NativeExpertSlice{options.world, options.rank, m.expert_first, m.expert_end - m.expert_first},
            m.row_capacity, options.tier_options, options.tier_sha256, options.ooo_subset, options.hip_hit_graphs, reserve_bytes);
        if (options.allow_graphs && options.world == 2 && !options.ooo_subset) {
            m.graph_spans = true;
            m.segment_graphs = std::make_unique<Impl::SegmentGraphs>(m.plan.steps.size(), true);
        }
        if (options.allow_graphs && options.world == 1) {
            const auto r = std::min<unsigned>(8, m.row_capacity);
            m.shadow.residual = m.track<float>(r * hc * H);
            m.shadow.expanded = m.track<float>(r * hc * H);
            m.shadow.x = m.track<float>(r * H);
            m.shadow.mix = m.track<ds41::HcMix>(r);
            m.shadow.scores = m.track<float>(r * c.n_routed_experts);
            m.shadow.weights = m.track<float>(r * K);
            m.shadow.ids = m.track<unsigned>(r * K);
            m.shadow.index = m.track<unsigned>(r * attn::kTopK);
            std::vector<unsigned> prefix(m.shadow.index.n);
            for (unsigned i = 0; i < prefix.size(); ++i) prefix[i] = i % attn::kTopK;
            check(hipMemcpy(m.shadow.index.p, prefix.data(), m.shadow.index.bytes(), hipMemcpyHostToDevice), "probe index");
            m.shadow.counts = m.track<unsigned>(r);
            m.shadow.ring = m.track<std::uint8_t>(AttentionHost::ring_capacity * attn::kWindowEntryBytes);
        }
        for (auto& step : m.plan.steps)
            if (step.op == Op::routed_experts) step.identity = m.native->identity();
    }
#endif
    load_seconds_ = seconds_since(t_load);
}

void BatchForward::share_prefill_weights(PrefillOptions& out) const {
    const auto& m = *impl_;
    if (out.rank != m.options.rank || out.world != m.options.world)
        throw std::invalid_argument("ds41 prefill: mismatched batch partition");
#ifdef STRIX_HAVE_TIERSTREAM_HIP
    out.native = m.native.get();
#endif
    out.shared_weights = file_form_weights();
    out.group_seed_consumer_stream = stream();
    out.shared_router_bf16.clear();
    out.shared_engram_f8.clear();
    for (const auto& name : m.router_bf16) out.shared_router_bf16.emplace(name, m.devh(name));
    for (const auto& name : m.f8)
        if (name.ends_with("engram_kv.weight")) out.shared_engram_f8.emplace(name, m.dev(name));
    out.shared_engram_reader = out.engram_direct_io ? m.engram_reader : nullptr;
    out.shared_engram_reader_lazy = out.engram_direct_io ? m.engram_reader_lazy : nullptr;
    out.expert_tp = m.expert_tp;
    out.hybrid_banks = m.routed_rot_lut.active() ? &m.routed_rot_lut : nullptr;
    out.hybrid_overlay = m.prefill_overlay;
    out.hybrid_layers.clear();
    if (out.hybrid_banks) {
        out.hybrid_layers.resize(m.options.layers);
        for (unsigned l = m.options.first_layer; l < m.options.layers; ++l)
            out.hybrid_layers[l] = m.routed_rot_lut.replaces(l);
    }
    out.hybrid_head = m.hybrid_head.size() == 1U ? &m.hybrid_head.front().second.view : nullptr;
    out.trellis = m.prefill_trellis;  // STRIX_DS41_TRELLIS_PREFILL=1 only (else nullptr: Q8_0 as before)
    out.k2_experts = m.k2.active() ? &m.k2 : nullptr;  // STRIX_DS41_K2_EXPERTS=1 only
}

std::map<std::string, std::uint64_t> BatchForward::file_form_weight_sizes(const std::filesystem::path& gguf,
        const BatchForwardOptions& options, std::vector<bool>* hybrid_layers,
        std::shared_ptr<const strix::weight::hybrid_rot_lut::Overlay>* prefill_overlay,
        std::set<std::string>* trellis_replaced) {
    namespace hy = strix::weight::hybrid_rot_lut;
    if (options.layers == 0U || options.first_layer >= options.layers)
        throw std::invalid_argument("deepseek41 batch forward: first_layer must be in [0, layers)");
    const auto model = validate_for_batch(gguf, options);
    const hy::Overlay hybrid_ov = batch_overlay(model, options);
    const auto routed_plan = plan_routed_for(model, hybrid_ov);
    if (hybrid_layers) {
        hybrid_layers->assign(options.layers, false);
        for (unsigned l = options.first_layer; l < options.layers; ++l)
            (*hybrid_layers)[l] = routed_plan.replaces(l);
    }
    const auto plan = build_decode_plan(model, options.first_layer, options.layers, options.first_layer == 0U, true);
    const bool hybrid_head = hy::head_shape_admitted(hybrid_ov, model.config.vocab_size, model.config.hidden_size);
    auto sizes = resident_weight_sizes(model, plan, options, &routed_plan, hybrid_head);
    if (trellis_replaced) *trellis_replaced = trellis_replaced_names(plan, options);
    // Host-side mirror of file_form_weights(): drop every tensor the load may convert (the same default-on
    // switches as Impl's load; an overlay may pack any site), so the result never claims a converted tensor.
    const auto env_on = [](const char* name) { const char* v = ::strix::envcfg::lookup_unrecorded(name); return !(v && *v == '0'); };
    const char* overlay = ::strix::envcfg::lookup_unrecorded("STRIX_DS41_OVERLAY");
    const bool may_pack = (!options.weights_overlay.empty() || (overlay != nullptr && *overlay != 0 && std::string(overlay) != "0")) &&
                          env_on("STRIX_DS41_BATCH_PACKED");
    const bool router_bf16 = env_on("STRIX_DS41_ROUTER_BF16"), f16_as_f8 = env_on("STRIX_DS41_F16_AS_F8");
    const auto dense_u6 = ds41::dense_u6::mode_from_env();  // onfly U6 sites are converted too (default off: none)
    std::erase_if(sizes, [&](const auto& entry) {
        const std::string& n = entry.first;
        if (ds41::dense_u6::site(n, dense_u6)) return true;
        if (router_bf16 && n.ends_with("ffn_gate_inp.weight")) return true;
        if (f16_as_f8 && n.ends_with("engram_kv.weight")) return true;
        return may_pack && (n.ends_with("attn_q_a.weight") || n.ends_with("attn_q_b.weight") || n.ends_with("attn_kv.weight") ||
                            n.ends_with("attn_output_a.weight") || n.ends_with("attn_output_b.weight") || n == "output.weight" ||
                            n.ends_with("_shexp.weight"));
    });
    if (prefill_overlay)
        *prefill_overlay = hybrid_ov.on() ? std::make_shared<hy::Overlay>(std::move(hybrid_ov)) : nullptr;
    return sizes;
}

}  // namespace strix::deepseek41
