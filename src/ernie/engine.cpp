#include "strix/ernie/engine.hpp"
#include "strix/ernie/attention.hpp"

#include "core/bf16_reference.hpp"
#include "moe_core/latent_experts_reference.hpp"
#include "moe_core/reference.hpp"
#include "strix/hc/hc_ref.hpp"
#include "strix/moe/declared_exp.hpp"
#include "strix/numeric/declared.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::ernie {
namespace {

namespace names = data::weights::checkpoint::tensor_names;

namespace d = data::dims;
namespace a = data::attention;
namespace m = data::moe;
namespace x = data::extras;
using model::nearest_float;
using model::narrow;
constexpr auto kStreams = narrow<unsigned>(x::hc_mult);
constexpr auto kRmsEps = nearest_float(a::rms_norm_eps);
// The declared order: every RMS sum in the lane-strided halving tree of the device parallel row norm.
attn::ReferenceOrder norm_order(const ReferenceShape& s) {
    return s.contracts.declared_order ? attn::ReferenceOrder::declared : attn::ReferenceOrder::sequential;
}
constexpr auto kHcEps = nearest_float(x::hc_eps);
constexpr auto kSinkhornIters = narrow<unsigned>(x::hc_sinkhorn_iters);
static_assert(d::n_kv_heads == 1 && a::kv_lora_rank == d::head_dim && a::v_head_dim == d::head_dim);
static_assert(a::rope_interleave && a::gate_use_q_lora && a::use_vha && a::qk_norm == "per_head");
static_assert(m::latent_moe_use_norm && m::moe_split_feature_routing && m::n_shared_experts == 1 &&
              !m::moe_shared_expert_gate && m::routed_scaling_factor_learnable && !x::tie_word_embeddings);

std::size_t elements(unsigned rows, unsigned columns) {
    return std::size_t{rows} * columns;
}

hc::Spec hc_spec(unsigned hidden, hc::Site site, bool checkpoint = false) {
    hc::Spec spec{};
    spec.hidden = hidden;
    spec.streams = kStreams;
    spec.site = site;
    spec.sinkhorn_iters = kSinkhornIters;
    spec.post_magnitude = nearest_float(x::hc_post_magnitude);
    spec.pre_eps = spec.comb_eps = spec.norm_eps = kHcEps;
    if (checkpoint) {
        spec.norm_eps = kRmsEps;
        spec.store = hc::Store::bf16;
    }
    return spec;
}

} // namespace

ReferenceShape checkpoint_reference_shape() {
    return {
        narrow<unsigned>(d::hidden), narrow<unsigned>(d::vocab), narrow<unsigned>(d::intermediate),
        narrow<unsigned>(m::moe_latent_size), narrow<unsigned>(m::moe_intermediate_size),
        narrow<unsigned>(d::n_heads), narrow<unsigned>(d::head_dim), narrow<unsigned>(a::qk_rope_head_dim),
        narrow<unsigned>(a::q_lora_rank), narrow<unsigned>(a::o_groups), narrow<unsigned>(a::o_lora_rank),
        narrow<unsigned>(a::vha_rank),
        {.score = moe::route_score_named(m::scoring_func), .selection_bias = true,
         .experts = kExpertCount, .top_k = narrow<unsigned>(m::num_experts_per_tok),
         .n_group = narrow<unsigned>(m::n_group), .topk_group = narrow<unsigned>(m::topk_group),
         .renormalize = m::norm_topk_prob, .scale = nearest_float(m::routed_scaling_factor)}
    };
}

FirstRowReference::FirstRowReference(ReferenceShape shape, ReferenceRead read_weights, ReferenceActivation activation)
    : FirstRowReference(shape, std::move(read_weights), activation, {}, {}) {}

FirstRowReference::FirstRowReference(ReferenceShape shape, ReferenceRead read_weights, ReferenceActivation activation,
                                     ReferenceProject projection, ExpertObserver observe_expert)
    : shape_(shape), read_(std::move(read_weights)), activation_(activation), project_(std::move(projection)),
      observe_expert_(std::move(observe_expert)) {
    const auto& s = shape_;
    if (!read_ || !activation_ || !s.hidden || !s.vocab || !s.dense_width || !s.latent_width || !s.expert_width ||
        !s.heads || !s.head_dim || s.heads > std::numeric_limits<unsigned>::max() / s.head_dim ||
        !s.q_rank || !s.o_groups || !s.o_rank || s.heads % s.o_groups != 0 ||
        s.o_groups > std::numeric_limits<unsigned>::max() / s.o_rank ||
        !s.vha_rank || s.rope_dim > s.head_dim || s.rope_dim % 2 != 0 ||
        moe::validate(s.route) || s.route.math != moe::RouteMath::native)
        throw std::invalid_argument("ERNIE: invalid first-row binding");
}

std::vector<float> FirstRowReference::read(const std::string& name, std::size_t count, std::size_t first) const {
    std::vector<float> values(count);
    read_(name, values, first);
    return values;
}

void FirstRowReference::project(const std::string& name, std::span<const float> input, std::span<float> output) const {
    if (project_) project_(name, input, output, 1);
    else core::linear_reference(read(name, output.size() * input.size()), input, output);
}

std::vector<float> FirstRowReference::attention(const std::string& prefix, std::span<const float> input) const {
    return attention_reference_first_hca(prefix, shape_, read_, input, project_);
}

// GCC 15 -O2 reports -Wfree-nonheap-object on the routed reference's scratch vectors once they are inlined through
// the latent-expert lambdas (a vector freed at its own data pointer); a false positive, scoped to this function.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfree-nonheap-object"
#endif
void FirstRowReference::feed_forward(unsigned layer_id, const std::string& layer, std::span<const float> input,
                                     LayerResult& result) const {
    const auto& s = shape_;
    const auto activate = [this](float gate, float up) {
        const float value = activation_(gate, up, nearest_float(m::activation_situ_beta),
                                        nearest_float(m::activation_situ_linear_beta));
        return shape_.contracts.checkpoint_stores ? attn::group_indexer::bf16_round(value) : value;
    };
    const auto glu = [&](const std::string& gate, const std::string& up, const std::string& down,
                         unsigned width, std::span<const float> in, std::span<float> out) {
        std::vector<float> gate_values(width), up_values(width);
        project(gate, in, gate_values);
        project(up, in, up_values);
        moe::activate_glu_reference(gate_values, up_values, gate_values, activate, [](float value) { return value; });
        project(down, gate_values, out);
    };
    if (!layer_has_moe(layer_id)) {
        glu(layer + std::string(names::dense_gate), layer + std::string(names::dense_up), layer + std::string(names::dense_down),
            s.dense_width, input, result.ffn);
        return;
    }
    const auto prefix = layer + std::string(names::moe_prefix);
    std::vector<float> select(s.route.experts), mix(s.route.experts);
    project(prefix + std::string(names::router_select), input, select);
    project(prefix + std::string(names::router_mix), input, mix);
    auto gain = read(prefix + std::string(names::router_gain), s.route.experts);
    result.experts.resize(s.route.top_k);
    result.expert_weights.resize(s.route.top_k);
    const auto bias = read(prefix + std::string(names::router_bias), s.route.experts);
    // The declared order binds the declared exp of the device router; the plain reference keeps the native exp.
    if (s.contracts.declared_order)
        moe::route_split_logits_ref<moe::declared_math::DeclaredGluMath>(s.route, select, mix, bias, gain,
            result.experts, result.expert_weights, nearest_float(m::router_renorm_floor));
    else
        moe::route_split_logits_ref<moe::NativeGluMath>(s.route, select, mix, bias, gain, result.experts,
            result.expert_weights, nearest_float(m::router_renorm_floor));

    const auto project_expert = [&](unsigned id, moe::ExpertProjection kind,
                                    std::span<const float> value, std::span<float> out) {
        if (observe_expert_) observe_expert_(layer_id, id, value, kind == moe::ExpertProjection::down);
        const auto expert = prefix + std::string(names::experts_prefix) + std::to_string(id) + ".";
        if (kind == moe::ExpertProjection::gate_up) {
            project(expert + std::string(names::routed_gate), value, out.first(s.expert_width));
            project(expert + std::string(names::routed_up), value, out.subspan(s.expert_width));
        } else {
            project(expert + std::string(names::routed_down), value, out);
        }
    };
    const auto epsilon = kRmsEps;
    moe_core::latent_experts_reference(input, read(prefix + std::string(names::latent_norm), s.latent_width), epsilon,
        [&](auto in, auto out) { project(prefix + std::string(names::latent_up), in, out); },
        [&](auto in, auto out) {
            moe::combine_routed_reference(s.expert_width, in, result.experts, result.expert_weights,
                project_expert, activate, [](float v) { return v; }, out);
            if (s.contracts.checkpoint_stores) core::round_bf16_reference(out);
        },
        [&](auto in, auto out) { project(prefix + std::string(names::latent_down), in, out); },
        [&](auto in, auto out) {
            const auto shared = prefix + std::string(names::shared_experts_prefix);
            glu(shared + std::string(names::routed_gate), shared + std::string(names::routed_up), shared + std::string(names::routed_down), s.expert_width, in, out);
        }, result.ffn, s.contracts.norm_routed_output ? moe_core::LatentNormSite::routed_output
                                                     : moe_core::LatentNormSite::expert_input, norm_order(s));
    if (s.contracts.checkpoint_stores) core::round_bf16_reference(result.ffn);
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

LayerResult FirstRowReference::block(unsigned layer, std::span<const float> streams) const {
    if (layer >= kLayerCount || layer_is_mla(layer))
        throw std::invalid_argument("ERNIE: first-row reference requires a target HCA layer");
    const auto prefix = target_layer_prefix(layer) + std::string(names::attention);
    return block(layer, streams, [&](auto row) { return attention(prefix, row); });
}

LayerResult FirstRowReference::block(unsigned layer, std::span<const float> streams,
                                     const AttentionRow& attend) const {
    if (layer >= kLayerCount || !attend)
        throw std::invalid_argument("ERNIE: invalid target block binding");
    auto site = hc_spec(shape_.hidden, hc::Site::sublayer, shape_.contracts.checkpoint_hc);
    const auto epsilon = kRmsEps;
    const auto prefix = target_layer_prefix(layer);
    const auto run_site = [&](std::string_view name, std::string_view norm, std::span<const float> residual,
                              std::span<float> next, const auto& compute) {
        const auto hp = prefix + std::string(name);
        const float scale[] = {read(hp + "alpha_pre", 1).front(), read(hp + "alpha_post", 1).front(),
                               read(hp + "alpha_res", 1).front()};
        const auto fn = read(hp + "mapping_proj.weight", site.flat() * site.mix_rows());
        const auto base = read(hp + "bias", site.mix_rows());
        const auto mix_epsilon = shape_.contracts.checkpoint_hc
            ? hc::MixEpsilon::outside_sqrt : hc::MixEpsilon::inside_sqrt;
        auto mix = hc::mixes(site, residual, {{}, fn, base, scale, hc::FnLayout::feature_major, mix_epsilon});
        std::vector<float> normalized(shape_.hidden);
        const auto variance = shape_.contracts.checkpoint_hc
            ? hc::CollapseVariance::before_store : hc::CollapseVariance::after_store;
        hc::collapse_rms_bf16(site, residual, mix.pre, read(prefix + std::string(norm), normalized.size()), epsilon, variance,
                              normalized, norm_order(shape_));
        hc::expand(site, compute(normalized), residual, mix, next);
    };
    LayerResult result{std::vector<float>(site.flat()), std::vector<float>(shape_.hidden),
                       std::vector<float>(site.flat()), {}, {}};
    run_site(names::attention_hc, names::attention_norm, streams, result.attention_streams,
             attend);
    run_site(names::ffn_hc, names::ffn_norm, result.attention_streams, result.streams,
             [&](auto row) -> std::span<const float> {
                 feed_forward(layer, prefix, row, result);
                 return result.ffn;
             });
    return result;
}

std::vector<float> FirstRowReference::embed(std::uint32_t token) const {
    if (token >= shape_.vocab) throw std::out_of_range("ERNIE: token outside reference vocabulary");
    const auto site = hc_spec(shape_.hidden, hc::Site::head);
    const auto embedding = read(std::string(names::embedding), shape_.hidden, elements(token, shape_.hidden));
    std::vector<float> streams(site.flat());
    for (unsigned i = 0; i < site.streams; ++i)
        std::ranges::copy(embedding, streams.begin() + static_cast<std::ptrdiff_t>(elements(i, shape_.hidden)));
    return streams;
}

std::vector<float> FirstRowReference::head_input(std::span<const float> streams) const {
    auto site = hc_spec(shape_.hidden, hc::Site::head, shape_.contracts.checkpoint_hc);
    const auto fn = read(std::string(names::head_fn), site.flat() * site.mix_rows());
    const auto base = read(std::string(names::head_base), site.mix_rows());
    const auto scale = read(std::string(names::head_scale), 1);
    const auto mix = hc::mixes(site, streams, {{}, fn, base, scale, hc::FnLayout::feature_major});
    std::vector<float> row(shape_.hidden);
    hc::collapse(site, streams, mix.pre, row);
    const auto epsilon = kRmsEps;
    core::rms_norm_bf16_reference(row, read(std::string(names::head_norm), row.size()), epsilon, false, norm_order(shape_));
    return row;
}

std::vector<float> FirstRowReference::raw_logits(std::span<const float> streams) const {
    const auto row = head_input(streams);
    std::vector<float> logits(shape_.vocab);
    project(std::string(names::head), row, logits);
    return logits;
}

std::vector<float> FirstRowReference::embedding_first_block_logits(std::uint32_t token) const {
    return raw_logits(block(0, embed(token)).streams);
}

} // namespace strix::ernie
