#include "strix/ernie/pair_plan.hpp"

#include "strix/deploy/binding.hpp"
#include "strix/dist/transport_spec.hpp"
#include "strix/indexed_attention_state.hpp"
#include "strix/pair/first_token.hpp"
#include "strix/pair/rank_image.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <string>
#include <tuple>
#include <utility>

namespace strix::ernie {
namespace {

namespace names = data::weights::checkpoint::tensor_names;

namespace layers = pair::layers;

constexpr auto kWindow = model::narrow<std::uint32_t>(data::attention::sliding_window);
constexpr auto kHcaWidth = model::narrow<std::uint64_t>(data::dims::head_dim);
constexpr auto kKvBlock = model::narrow<std::uint64_t>(data::weights::checkpoint::weight_block_size[1]);
constexpr std::uint32_t kPairProtocol = 0x324E5245U;  // "ERN2", the FourCC style of the other engines' pair hellos
constexpr std::uint64_t kPlanBlocks = 16;
constexpr std::string_view kHelloArch = "cpu";          // host first-token path: no device architecture
constexpr SparseLatentRowDims kMlaRow{model::narrow<std::uint64_t>(data::attention::mla::kv_lora_rank), kKvBlock,
                                      model::narrow<std::uint64_t>(data::attention::mla::qk_rope_head_dim),
                                      model::narrow<std::uint64_t>(data::attention::indexer::index_head_dim),
                                      model::narrow<std::uint64_t>(data::weights::checkpoint::expert_block_columns)};

// Candidate compact layouts (shared formulas, ERNIE dimensions).
static_assert(kHcaWidth % kKvBlock == 0 && kMlaRow.valid());
constexpr bool compress_ratios_valid() {
    for (unsigned layer = 0; layer < kLayerCount; ++layer)
        if (data::attention::compress_ratios[layer] == 0) return false;  // negative marks a sparse-MLA layer
    return true;
}
static_assert(compress_ratios_valid(), "a compressed-history layer needs a ratio of at least 1");
constexpr auto kHcaEntry = block_scaled_fp8_row_bytes(kHcaWidth, kKvBlock);
constexpr auto kMlaEntry = sparse_latent_row_bytes(kMlaRow);

using deploy::checked_add;

PairLayer describe_layer(std::uint32_t layer, std::uint32_t context) {
    PairLayer result{};
    result.id = layer;
    result.routed = layer_has_moe(layer);
    if (layer_is_mla(layer)) {
        result.attention = PairAttention::sparse_mla;
        result.history_rows = context;
        result.kv_bytes = context * kMlaEntry;
    } else {
        result.attention = PairAttention::hca;
        result.compression_ratio = static_cast<std::uint32_t>(data::attention::compress_ratios[layer]);
        const auto rows = compressed_history_rows(context, kWindow, result.compression_ratio);
        result.history_rows = rows.history_rows;
        result.compressed_rows = rows.compressed_rows;
        result.kv_bytes = (result.history_rows + result.compressed_rows) * kHcaEntry;
        // Unfused carry budget: retain projection and gate in F32 for a
        // complete incomplete-group window; APE itself is in the weights.
        result.carry_bytes = compressed_history_carry_bytes(result.compression_ratio, kHcaWidth);
    }
    return result;
}

// Chain declaration: no measured ERNIE rates exist, so every layer costs one unit (the head one more), both ranks read at one declared
// rate, and a link hop moves one activation row per ms. State is the exact per-layer cache bytes at the context.
}  // namespace

PairLayer describe_pair_layer(std::uint32_t layer, std::uint32_t context) { return describe_layer(layer, context); }

PairChainInput pair_chain_input(const PairLimits& limits) {
    if (limits.context == 0 || limits.context > data::dims::max_context || limits.prefill_rows == 0 ||
        limits.prefill_rows > limits.context)
        throw std::invalid_argument("ERNIE pair: invalid context or prefill width");
    PairChainInput in;
    const auto rate = static_cast<double>(kPairRowBytes);
    for (std::uint32_t rank = 0; rank < 2U; ++rank) {
        pair::chain::Device device;
        device.name = "rank" + std::to_string(rank);
        device.layer_ms_per_row.assign(kLayerCount, 1.0);
        device.tail_ms_per_row = 1.0;  // final norm + head count as one more unit on the last stage
        device.read_bytes_per_ms = rate;
        in.devices.push_back(std::move(device));
    }
    in.links.push_back({rate, rate, 0.0});
    in.shape.layers = kLayerCount;
    in.shape.seam_bytes_per_row = rate;
    in.shape.state_bytes_per_row.assign(kLayerCount, 0.0);
    for (std::uint32_t layer = 0; layer < kLayerCount; ++layer) {
        const auto state = describe_layer(layer, limits.context);
        const auto bytes = static_cast<double>(state.kv_bytes + state.carry_bytes);
        in.shape.state_fixed_bytes.push_back(bytes);
        in.shape.read_bytes_per_token.push_back(bytes);
    }
    in.shape.head_bytes = static_cast<double>(kPairLogitsBytes);
    // A representative prompt of kPlanBlocks windows of the prefill width: the flow shop only separates cuts once
    // two or more windows overlap across the ranks.
    in.request.split = pair::chain::Split::layer_cut;
    in.request.cuts = {0U};
    in.request.rows = std::uint64_t{limits.prefill_rows} * kPlanBlocks;
    in.request.blocks = {limits.prefill_rows};
    in.request.decoders = {1U};
    in.request.max_stages = 2U;
    in.request.state_rows = limits.context;
    in.request.decode_tokens = 1.0;
    in.request.layer_owned_state = true;
    in.request.price_layer_owned_decode = true;
    return in;
}

std::uint32_t pair_cut(const PairLimits& limits) {
    const auto in = pair_chain_input(limits);
    const auto plan = pair::chain::choose(in.devices, in.links, in.shape, in.request).best;
    if (!plan.valid || plan.cuts.size() != 3U)
        throw std::invalid_argument("ERNIE pair: the layer planner found no cut: " + plan.reason);
    return plan.cuts[1];
}

std::vector<pair::split::Stage> decode_split_stages(const Inventory& inventory, std::uint32_t context) {
    namespace split = pair::split;
    namespace att = data::attention;
    enum Kind : std::size_t { attn_in, attn_heads, attn_gate_o, attn_out, dense_gu, dense_down, ffn, shared_gu, experts, kKinds };
    constexpr double kBf16 = 2.0, kF32 = 4.0;
    const auto heads = model::narrow<std::uint32_t>(data::dims::n_heads);
    const auto hidden = model::narrow<std::uint32_t>(data::dims::hidden);
    const auto blocks = [](std::uint64_t rows) { return model::narrow<std::uint32_t>((rows + 63U) / 64U); };
    std::array<std::array<double, kKinds>, kLayerCount> bytes{};
    std::array<bool, kLayerCount> grouped_o{};
    std::array<std::uint64_t, kLayerCount> dense_rows{}, shared_rows{};
    double embed_bytes = 0.0, embed_rows = 0.0, head_bytes = 0.0, tail_bytes = 0.0, vocab_rows = 0.0;
    for (const auto& [name, tensor] : inventory.tensors) {
        if (tensor.drafter) continue;
        const auto b = static_cast<double>(tensor.payload.range.bytes);
        const auto rows = tensor.shape.empty() ? std::uint64_t{0} : tensor.shape.front();
        const auto has = [&name](std::string_view part) { return name.find(part) != std::string::npos; };
        if (!tensor.layer) {
            if (tensor.module == Module::embedding) { embed_bytes += b; embed_rows = std::max(embed_rows, static_cast<double>(rows)); }
            else if (tensor.module == Module::lm_head) { head_bytes += b; vocab_rows = std::max(vocab_rows, static_cast<double>(rows)); }
            else tail_bytes += b;
            continue;
        }
        const auto layer = *tensor.layer;
        if (layer >= kLayerCount) throw std::invalid_argument("ERNIE split stages: layer out of range for " + name);
        auto& at = bytes[layer];
        switch (tensor.module) {
        case Module::routed_expert: at[experts] += b; break;
        case Module::shared_expert:
            if (has("w2")) at[ffn] += b;
            else { at[shared_gu] += b; if (!has("_scale_inv")) shared_rows[layer] = std::max(shared_rows[layer], rows); }
            break;
        case Module::router: case Module::latent_projection: at[ffn] += b; break;
        case Module::dense_mlp:
            if (has("down_proj")) at[dense_down] += b;
            else { at[dense_gu] += b; if (!has("_scale_inv")) dense_rows[layer] = std::max(dense_rows[layer], rows); }
            break;
        case Module::attention_gate: at[attn_gate_o] += b; break;
        case Module::hca: case Module::mla:
            if (has("o_proj")) at[attn_out] += b;
            else if (has("linear_o_group_proj")) { at[attn_gate_o] += b; grouped_o[layer] = true; }
            else if (has("linear_q_up_proj") || has("q_b_proj") || has("kv_b_proj")) at[attn_heads] += b;
            else at[attn_in] += b;
            break;
        default: at[attn_in] += b; break;  // norms, hyper-connections, compressor, indexers, value-head mix
        }
    }
    if (inventory.tensors.empty()) throw std::invalid_argument("ERNIE split stages: empty inventory");
    std::vector<split::Stage> out;
    const auto add = [&out](std::string_view name, std::uint32_t layer, split::Axis axis, std::uint32_t units, double b,
                            split::Join join, double join_bytes) {
        split::Stage st;
        st.name = name;
        st.layer = layer;
        st.axis = axis;
        st.units = units;
        st.bytes = b;
        st.join = join;
        st.join_bytes_per_row = join_bytes;
        out.push_back(st);
        return &out.back();
    };
    {
        auto* e = add("embed", 0U, split::Axis::replicated, 1U, 0.0, split::Join::none, 0.0);
        e->bytes_per_row = embed_rows > 0.0 ? embed_bytes / embed_rows : 0.0;
    }
    const auto top_k = model::narrow<std::uint32_t>(data::moe::num_experts_per_tok);
    const auto pool = model::narrow<std::uint32_t>(data::moe::n_routed_experts);
    const auto latent = static_cast<double>(data::moe::moe_latent_size);
    for (std::uint32_t layer = 0; layer < kLayerCount; ++layer) {
        const auto& at = bytes[layer];
        const auto state = describe_layer(layer, context);
        const bool mla = layer_is_mla(layer);
        const double head_out = static_cast<double>(heads) *
            static_cast<double>(mla ? data::attention::mla::v_head_dim : data::attention::v_head_dim);
        add("attn_in", layer, split::Axis::replicated, 1U, at[attn_in], split::Join::none, 0.0);
        add("attn_heads", layer, split::Axis::heads, heads, at[attn_heads], split::Join::gather, head_out * kBf16)
            ->bytes_per_row = static_cast<double>(state.kv_bytes);
        const auto groups = grouped_o[layer] ? model::narrow<std::uint32_t>(att::o_groups) : heads;
        const double gated = grouped_o[layer] ? static_cast<double>(att::o_groups) * static_cast<double>(att::o_lora_rank) : head_out;
        add("attn_gate_o", layer, split::Axis::heads, groups, at[attn_gate_o], split::Join::gather, gated * kBf16);
        add("attn_out", layer, split::Axis::columns, blocks(hidden), at[attn_out], split::Join::gather, hidden * kF32);
        if (!layer_has_moe(layer)) {
            if (at[dense_gu] + at[dense_down] > 0.0) {
                add("dense_gu", layer, split::Axis::columns, std::max(1U, blocks(dense_rows[layer])), at[dense_gu],
                    split::Join::gather, static_cast<double>(dense_rows[layer]) * kBf16);
                add("dense_down", layer, split::Axis::columns, blocks(hidden), at[dense_down], split::Join::gather, hidden * kF32);
            }
            continue;
        }
        add("ffn", layer, split::Axis::replicated, 1U, at[ffn], split::Join::none, 0.0);
        add("shared_gu", layer, split::Axis::columns, std::max(1U, blocks(shared_rows[layer])), at[shared_gu], split::Join::none, 0.0);
        auto* slots = add("experts", layer, split::Axis::slots, top_k, at[experts] / static_cast<double>(pool),
                          split::Join::slots, latent * kBf16);
        slots->pool = pool;
        slots->resident = true;
    }
    add("tail", kLayerCount - 1U, split::Axis::replicated, 1U, tail_bytes, split::Join::none, 0.0);
    add("head", kLayerCount - 1U, split::Axis::vocab, std::max(1U, blocks(static_cast<std::uint64_t>(vocab_rows))), head_bytes,
        split::Join::pick, 8.0);
    return out;
}

namespace {

PairPlan build_pair_plan(const Inventory& inventory, const device::Topology& topology,
                          const PairLimits& limits, std::string transport,
                          std::optional<std::uint32_t> local_rank) {
    const auto owns = [&](std::uint32_t rank) { return pair::covers_rank(local_rank, rank); };
    if (!inventory.has_manifest ||
        (!local_rank && (!inventory.missing_shards.empty() || inventory.missing_known_tensors != 0)))
        throw std::invalid_argument("ERNIE pair: a complete validated checkpoint inventory is required");
    if (topology.nodes.size() != 2 || topology.nodes[0].rank != 0 || topology.nodes[1].rank != 1 ||
        !std::ranges::any_of(topology.links, [](const auto& link) { return link.a == 0 && link.b == 1; }))
        throw std::invalid_argument("ERNIE pair: topology requires ranks 0 and 1 with a direct link");
    const auto ranks = strix::plan::rank_devices(&topology);
    const auto legacy_cut = pair_cut(limits);
    auto cut = legacy_cut;
    if (strix::plan::asymmetric_bandwidth(ranks)) {
        // Rank-scoped copies omit peer weights. Use the shared cache geometry here;
        // exact weight, scratch and staging admission below uses the local packed image.
        std::array<strix::plan::LayerMemory, kLayerCount> memory{};
        std::array<strix::plan::LayerMemory, 2> fixed{};
        for (std::uint32_t rank = 0; rank < ranks.size(); ++rank)
            fixed[rank].resident_bytes = checked_add(limits.scratch[rank], limits.reserve[rank]);
        for (std::uint32_t layer = 0; layer < kLayerCount; ++layer) {
            const auto state = describe_layer(layer, limits.context);
            memory[layer] = {state.carry_bytes, state.kv_bytes};
        }
        cut = strix::plan::rank_cut(kLayerCount, legacy_cut, ranks,
            [&](std::uint32_t at) { return strix::plan::layer_cut_fits(ranks, fixed, memory, at); });
    }
    if (local_rank) {
        // Range admission: a rank copy may omit shards that hold only the peer's tensors.
        if (inventory.missing_known.size() != inventory.missing_known_tensors)
            throw std::invalid_argument("ERNIE pair: rank scope needs the missing tensor names");
        pair::check_rank_scope(*local_rank, inventory.missing_known, [&](std::string_view name) { return pair_owner(name, cut); });
    }
    // The bring-up plan uses the existing USB4 host transport. Device buffers,
    // TCP endpoints and disjoint directed paths can bind after qualification.
    const dist::TransportSpellings host_only{"usb4auto", {}, "usb4-auto", false, false, false, {}};
    (void)dist::parse_transport(transport, host_only);
    if (limits.context == 0 || limits.context > data::dims::max_context ||
        limits.prefill_rows == 0 || limits.prefill_rows > limits.context ||
        !std::has_single_bit(limits.alignment) || limits.load_chunk_bytes == 0)
        throw std::invalid_argument("ERNIE pair: invalid context, prefill width, alignment, or staging limit");

    PairPlan plan{};
    plan.transport = std::string(dist::pair_transport.host);
    plan.limits = limits;
    std::array<std::size_t, kLayerCount> layer_tensor_count{};
    bool embedding = false, head = false;
    for (const auto& [name, tensor] : inventory.tensors) {
        const auto bytes = tensor.payload.range.bytes;
        if (tensor.module == Module::unclassified || bytes == 0 || !tensor.payload.source)
            throw std::invalid_argument("ERNIE pair: invalid source descriptor for " + name);
        weight::Slice verified;
        if (const auto status = weight::subslice(tensor.payload, {0, bytes}, verified); !status)
            throw std::invalid_argument(name + ": " + status.detail);
        if (tensor.drafter) {
            plan.draft_bytes = checked_add(plan.draft_bytes, bytes);
            continue;
        }
        if (tensor.layer && *tensor.layer >= kLayerCount)
            throw std::invalid_argument("ERNIE pair: target layer out of range for " + name);
        const bool first = tensor.layer ? *tensor.layer < cut : tensor.module == Module::embedding;
        if (!owns(first ? 0U : 1U)) continue; // Peer-owned tensor in a shard both ranks read.
        if (tensor.layer) ++layer_tensor_count[*tensor.layer];
        embedding |= !tensor.layer && tensor.module == Module::embedding;
        head |= !tensor.layer && tensor.module == Module::lm_head && name == names::head;
        plan.ranks[first ? 0U : 1U].tensors.push_back(
            {name, verified.source->shard_name(), tensor.module, tensor.layer, tensor.wire_dtype,
             tensor.shape, std::move(verified), 0});
    }
    bool all_layers = true;
    for (std::uint32_t layer = 0; layer < kLayerCount; ++layer)
        all_layers = all_layers && (!owns(layer < cut ? 0U : 1U) || layer_tensor_count[layer] != 0U);
    if ((owns(0U) && !embedding) || (owns(1U) && !head) || !all_layers)
        throw std::invalid_argument("ERNIE pair: missing embedding, head or target layer");
    plan.local = local_rank;

    for (std::uint32_t rank = 0; rank < plan.ranks.size(); ++rank) {
        auto& out = plan.ranks[rank];
        out.placement = {{0U, cut, kLayerCount}, rank};
        out.placement.check();
        const auto image = pair::pack_rank_image(out.tensors, limits.alignment);
        auto& memory = out.memory;
        memory.usable = topology.nodes[rank].memory_bytes;
        memory.weight_payload = image.payload;
        memory.weight_resident = image.resident;
        std::vector<pair::LayerState> state;
        for (auto layer = out.placement.first(); layer < out.placement.last(); ++layer) {
            const auto descriptor = describe_layer(layer, limits.context);
            state.push_back({descriptor.kv_bytes, descriptor.carry_bytes});
            out.layers.push_back(descriptor);
        }
        pair::RankTerms terms;
        terms.alignment = limits.alignment;
        terms.load_chunk_bytes = limits.load_chunk_bytes;
        terms.largest_tensor = image.largest;
        terms.row_bytes = kPairRowBytes;
        terms.rows = limits.prefill_rows;
        terms.logits_bytes = out.placement.head() ? kPairLogitsBytes : 0U;
        terms.scratch = limits.scratch[rank];
        terms.reserve = limits.reserve[rank];
        terms.layers = state;
        pair::account_rank_memory(memory, terms);
    }
    return plan;
}

} // namespace

std::optional<std::uint32_t> pair_owner(std::string_view name, std::uint32_t cut) {
    if (name.starts_with(names::drafter_prefix)) return std::nullopt;
    if (const auto layer = target_layer(name)) return *layer < cut ? 0U : 1U;
    return name == names::embedding ? 0U : 1U;
}

PairPlan make_pair_plan(const Inventory& inventory, const device::Topology& topology,
                        const PairLimits& limits, std::string transport,
                        std::optional<std::uint32_t> local_rank) {
    try {
        return build_pair_plan(inventory, topology, limits, std::move(transport), local_rank);
    } catch (const std::overflow_error&) {
        throw std::invalid_argument("ERNIE pair: byte count overflows");
    }
}

namespace {

class PairDeploymentProvider final : public deploy::FootprintProvider {
public:
    explicit PairDeploymentProvider(const PairPlan& pair) : pair_(pair) {}

    std::string model() const override { return "ernie-5.5-flash-preview"; }
    std::vector<std::string> topologies() const override { return {"pipeline"}; }
    std::vector<deploy::Format> formats(const std::string&) const override { return {{"native", "native"}}; }

    deploy::Footprint footprint(const deploy::Spec& spec, const deploy::Candidate& candidate,
                                std::uint32_t rank) const override {
        if (candidate.ranks != pair_.ranks.size() || pair_.local)
            throw std::invalid_argument("ERNIE deployment requires a complete two-rank checkpoint plan");
        if (candidate.context != pair_.limits.context)
            throw std::invalid_argument("deployment context differs from the ERNIE pair plan");
        if (spec.profile != "auto" && spec.profile != "exact")
            throw std::invalid_argument("ERNIE target-only pair planning requires the exact profile");
        if (spec.link != pair_.transport && !(spec.link == "usb4-auto" && pair_.transport == "usb4auto"))
            throw std::invalid_argument("deployment link differs from the ERNIE pair plan");

        const auto& memory = pair_.ranks.at(rank).memory;
        deploy::Footprint result;
        result.weights = memory.weight_resident;
        result.kv_total = deploy::checked_add(memory.kv_resident, memory.carry);
        result.workspace = deploy::checked_add(memory.scratch, memory.logits);
        result.staging = deploy::checked_add(memory.exchange, memory.load_staging);
        result.extra.emplace_back("pair_reserve", memory.reserve);
        return result;
    }

private:
    const PairPlan& pair_;
};

} // namespace

deploy::Plan resolve_pair_deployment(deploy::Spec spec, const PairPlan& pair) {
    if (!deploy::pinned(spec, "context")) spec.context = pair.limits.context;
    if (!spec.nodes) spec.nodes = static_cast<std::uint32_t>(pair.ranks.size());
    if (spec.link == "auto") spec.link = pair.transport;
    auto devices = spec.devices;
    if (devices.size() == pair.ranks.size()) {
        for (std::size_t rank = 0; rank < devices.size(); ++rank) {
            auto& device = devices[rank];
            if (device.mem_free_bytes <= device.mem_total_bytes)
                deploy::apply_budget(device, pair.ranks[rank].memory.usable);
        }
    }
    auto plan = deploy::resolve(spec, devices, PairDeploymentProvider(pair));
    if (!plan.refused) {
        plan.route_json = "{\"scope\":\"target-only-pair-bring-up\",\"cut\":" +
            std::to_string(pair.ranks[0].placement.last()) + ",\"prefill_rows\":" +
            std::to_string(pair.limits.prefill_rows) + "}";
    }
    return plan;
}

void stream_pair_weights(const PairRank& rank, std::span<std::byte> staging, const PairWeightWrite& write) {
    if (!rank.memory.admitted()) throw std::invalid_argument("ERNIE pair: rank exceeds usable memory");
    if (staging.size() > rank.memory.load_staging)
        throw std::invalid_argument("ERNIE pair: weight staging exceeds the admitted chunk");
    pair::stream_rank_image(std::span<const PairTensor>(rank.tensors), staging, write);
}

std::uint32_t run_pair_first_token(const PairPlan& plan, std::uint32_t rank,
    std::span<const std::uint32_t> prompt, std::string_view asset_sha256,
    std::string_view numeric_identity, dist::Transport& link, const PairFirstTokenOps& ops) {
    if (!plan.admitted() || rank >= plan.ranks.size() || (plan.local && *plan.local != rank)) {
        link.abort("ERNIE pair: first-token session failed");
        throw std::invalid_argument("ERNIE pair: an admitted two-rank plan is required");
    }
    pair::layers::FirstTokenSpec spec;
    spec.protocol = kPairProtocol;
    spec.cut = plan.ranks[rank].placement.cuts.at(1);
    spec.layers = kLayerCount;
    spec.context = plan.limits.context;
    spec.prefill_rows = plan.limits.prefill_rows;
    spec.vocab = data::dims::vocab;
    spec.row_bytes = kPairRowBytes;
    spec.gpu_arch = kHelloArch;
    return pair::layers::first_token(plan.ranks[rank].placement, rank, prompt, spec, asset_sha256, numeric_identity,
                                     link, ops);
}

} // namespace strix::ernie
