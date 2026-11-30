#pragma once

#include "strix/deploy/plan.hpp"
#include "strix/device/topology.hpp"
#include "strix/dist/transport.hpp"
#include "strix/ernie/inventory.hpp"
#include "strix/pair/chain.hpp"
#include "strix/pair/first_token.hpp"
#include "strix/pair/rank_memory.hpp"
#include "strix/pair/split_plan.hpp"

#include <array>
#include <optional>
#include <vector>

namespace strix::ernie {

inline constexpr std::size_t kPairRowBytes =
    model::narrow<std::size_t>(data::extras::hc_mult * data::dims::hidden) * sizeof(float);
inline constexpr std::size_t kPairLogitsBytes =
    model::narrow<std::size_t>(data::dims::vocab) * sizeof(float);

enum class PairAttention { hca, sparse_mla };

struct PairLayer {
    std::uint32_t id{};
    PairAttention attention{};
    bool routed{};
    std::uint32_t history_rows{}, compressed_rows{}, compression_ratio{};
    std::uint64_t kv_bytes{}, carry_bytes{};
};

// Per-layer cache state at a context length (the byte declaration the shared planner and the memory admission read).
[[nodiscard]] PairLayer describe_pair_layer(std::uint32_t layer, std::uint32_t context);

struct PairTensor {
    std::string name;
    std::string shard;
    Module module{};
    std::optional<unsigned> layer;
    std::string wire_dtype;
    std::vector<std::uint64_t> shape;
    weight::Slice source;
    std::uint64_t resident_offset{};
};

using PairMemory = pair::RankMemory;

struct PairRank {
    pair::layers::Placement placement;
    std::vector<PairLayer> layers;
    std::vector<PairTensor> tensors;
    PairMemory memory;
};

// Placement accounts one packed image and one context slot per rank. The three
// runtime budgets for each rank come from its allocator/shape probe and the
// operator's deployment reserve. All are charged against usable device memory.
struct PairLimits {
    std::uint32_t context{}, prefill_rows{};
    std::uint64_t alignment{}, load_chunk_bytes{};
    std::array<std::uint64_t, 2> scratch{}, reserve{};
};

struct PairPlan {
    std::array<PairRank, 2> ranks;
    PairLimits limits;
    std::string transport;
    std::uint64_t draft_bytes{};
    // Set for a rank-scoped plan: only this rank's tensors and memory are known.
    std::optional<std::uint32_t> local;
    [[nodiscard]] bool admitted() const noexcept {
        if (local) return *local < ranks.size() && ranks[*local].memory.admitted();
        return ranks[0].memory.admitted() && ranks[1].memory.admitted();
    }
};

// The whole-layer cut comes from the shared layer-chain planner (pair::chain, layer-owned state, priced layer-owned
// decode) fed with ERNIE's per-layer state bytes. ERNIE declares no measured rates yet: layers cost the same, both
// ranks read at one declared rate, the link moves one activation row per ms. The rank memory admission
// (pair::RankMemory) then checks the chosen cut. The inputs are data only (no checkpoint bytes), so a rank-scoped
// copy that omits the peer's shards chooses the same cut.
struct PairChainInput {
    std::vector<pair::chain::Device> devices;
    std::vector<pair::chain::Link> links;
    pair::chain::ModelShape shape;
    pair::chain::Request request;
};
[[nodiscard]] PairChainInput pair_chain_input(const PairLimits& limits);
[[nodiscard]] std::uint32_t pair_cut(const PairLimits& limits);

// Rank that owns a tensor under `cut` (first layer of rank 1); nullopt: drafter tensors, placed after the target.
[[nodiscard]] std::optional<std::uint32_t> pair_owner(std::string_view name, std::uint32_t cut);

// A whole-layer cut for first-token bring-up. This does not price the
// transport or qualify the native numerics. Rebuild with observed usable bytes
// and measured scratch before native allocation.
// With local_rank, the checkpoint copy may omit shards: every absent target
// tensor must belong to the other rank (drafter tensors stay deferred), and only
// the local rank's tensors and memory are planned and admitted.
[[nodiscard]] PairPlan make_pair_plan(const Inventory& inventory, const device::Topology& topology,
                                      const PairLimits& limits, std::string transport,
                                      std::optional<std::uint32_t> local_rank = std::nullopt);

// Admit the existing target-only bring-up layout against both observed devices.
[[nodiscard]] deploy::Plan resolve_pair_deployment(deploy::Spec spec, const PairPlan& pair);
// Rank owning a target tensor in the fixed cut; empty for drafter tensors.

// ERNIE's one-row decode pass as the shared split stages (strix/pair/split_plan.hpp), from the inventory's tensor bytes
// (drafter tensors excluded) and the attention state at `context`. Per layer:
//   attn_in      replicated: q down, kv, compressor, indexer, norms, hyper-connections, value-head mix, sinks;
//   attn_heads   heads (n_heads): q up (HCA) / q_b + kv_b (MLA) and the attend over the cache (bytes per row), then the
//                all-gather of the per-head outputs (the value-head mix reads every head);
//   attn_gate_o  heads: the value gate (+ the grouped o projection of HCA layers, units = o groups), gathered;
//   attn_out     columns (64-row blocks): o_proj, gathered;
//   dense layer: dense_gu (gate/up rows, gathered) and dense_down (rows, gathered);
//   MoE layer: ffn (replicated: router, latent down/up, latent norm, shared down), shared_gu (shared gate/up rows, no
//                join of its own), experts (resident slots: units = top_k of a pool of routed experts, one slot = one
//                expert's bytes, slot rows gathered and combined in the one-rank order).
// Globals: embed (replicated, one row), the final norm / HC contract (replicated), head (vocabulary, pick).
// Every join is exact (gather / slots / pick): the tensor form keeps the one-rank bits. Throws on an empty inventory.
[[nodiscard]] std::vector<pair::split::Stage> decode_split_stages(const Inventory& inventory, std::uint32_t context);

using PairWeightWrite = std::function<void(std::uint64_t resident_offset, std::span<const std::byte>)>;

// Bounded, serial source reads in shard/offset order. The writer consumes each
// chunk synchronously and publishes the new resident image only after success.
void stream_pair_weights(const PairRank& rank, std::span<std::byte> staging, const PairWeightWrite& write);

using PairFirstTokenOps = pair::layers::FirstTokenOps;

// Host coordination for the first-token run. The rank's native hooks own KV
// and execute only [first,last). Both ranks verify the same assets, geometry,
// numerics and prompt before the shared prefill pipe sends any activations.
// A fresh device session is required after failure.
[[nodiscard]] std::uint32_t run_pair_first_token(const PairPlan& plan, std::uint32_t rank,
    std::span<const std::uint32_t> prompt, std::string_view asset_sha256,
    std::string_view numeric_identity, dist::Transport& link, const PairFirstTokenOps& ops);

} // namespace strix::ernie
