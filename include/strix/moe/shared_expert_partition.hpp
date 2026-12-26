#pragma once
// Shared-expert TP-sharding vs full-replication placement planner, peer-agreement tag,
// and exact memory / wire budget helpers.
//
// Pure host/constexpr policy (SDK-free, model-agnostic): decides whether a MoE layer's
// shared expert is tensor-parallel sharded across ranks (requiring a hidden-dim all-reduce
// per MoE layer) or replicated in full on every rank (eliminating the shared-expert
// all-reduce in prefill and stripping the shared output from fused decode exchanges).

#include <cstdint>

namespace strix::moe {

enum class SharedExpertPlacement : std::uint8_t {
    sharded_tp = 0U,
    replicated = 1U,
};

[[nodiscard]] constexpr const char* shared_expert_placement_name(SharedExpertPlacement placement) noexcept {
    switch (placement) {
    case SharedExpertPlacement::replicated: return "replicated";
    case SharedExpertPlacement::sharded_tp:
    default: return "sharded_tp";
    }
}

struct SharedExpertPartition {
    SharedExpertPlacement placement = SharedExpertPlacement::sharded_tp;
    unsigned full_hidden = 0U;
    unsigned local_dim = 0U;
    unsigned offset = 0U;
    unsigned rank = 0U;
    unsigned world = 1U;
    bool needs_allreduce = false;

    [[nodiscard]] constexpr bool is_replicated() const noexcept {
        return placement == SharedExpertPlacement::replicated;
    }
};

[[nodiscard]] constexpr bool shared_expert_partition_valid(
    unsigned full_hidden, unsigned rank, unsigned world, bool replicate) noexcept {
    if (world == 0U || rank >= world) return false;
    if (full_hidden == 0U) return false;
    if (!replicate && world > 1U && (full_hidden % world) != 0U) return false;
    return true;
}

// Compute a rank's shared-expert intermediate slice and all-reduce requirement.
// When `world <= 1` or `replicate == true`, the rank holds the full intermediate width
// `[0, full_hidden)` and requires no cross-rank all-reduce.
[[nodiscard]] constexpr SharedExpertPartition plan_shared_expert_partition(
    unsigned full_hidden, unsigned rank, unsigned world, bool replicate) noexcept {
    SharedExpertPartition p{};
    p.full_hidden = full_hidden;
    p.rank = rank;
    p.world = world;
    if (world <= 1U || replicate) {
        p.placement = SharedExpertPlacement::replicated;
        p.local_dim = full_hidden;
        p.offset = 0U;
        p.needs_allreduce = false;
        return p;
    }
    const unsigned shard = full_hidden / world;
    p.placement = SharedExpertPlacement::sharded_tp;
    p.local_dim = shard;
    p.offset = rank * shard;
    p.needs_allreduce = true;
    return p;
}

// Rank-invariant 64-bit peer-agreement token encoding shared-expert placement, world size,
// full hidden width, and per-rank local dim. Two ranks agree iff their words are identical.
// Layout: [63:56]=tag(0x53 'S') [55:48]=placement [47:40]=world [39:20]=local_dim [19:0]=full_hidden
[[nodiscard]] constexpr std::uint64_t shared_expert_config_word(const SharedExpertPartition& p) noexcept {
    constexpr std::uint64_t kTag = 0x53ULL;
    const std::uint64_t pl = static_cast<std::uint64_t>(static_cast<std::uint8_t>(p.placement)) & 0xFFULL;
    const std::uint64_t w = static_cast<std::uint64_t>(p.world) & 0xFFULL;
    const std::uint64_t ldim = static_cast<std::uint64_t>(p.local_dim) & 0xFFFFFULL;
    const std::uint64_t fhid = static_cast<std::uint64_t>(p.full_hidden) & 0xFFFFFULL;
    return (kTag << 56U) | (pl << 48U) | (w << 40U) | (ldim << 20U) | fhid;
}

[[nodiscard]] constexpr bool shared_expert_config_matches(
    std::uint64_t local_word, std::uint64_t peer_word) noexcept {
    return local_word == peer_word;
}

[[nodiscard]] constexpr SharedExpertPlacement shared_expert_placement_from_config_word(
    std::uint64_t word) noexcept {
    const auto raw = static_cast<std::uint8_t>((word >> 48U) & 0xFFULL);
    return raw == static_cast<std::uint8_t>(SharedExpertPlacement::replicated)
        ? SharedExpertPlacement::replicated
        : SharedExpertPlacement::sharded_tp;
}

struct SharedExpertReplicationBudget {
    std::uint64_t extra_elements_per_layer = 0U;
    std::uint64_t extra_bytes_per_layer = 0U;
    std::uint64_t total_extra_bytes = 0U;
    std::uint64_t decode_wire_elems_saved_per_tok = 0U;
    unsigned prefill_allreduces_eliminated = 0U;
};

// Exact per-rank extra weight memory and cross-rank communication savings when replicating
// `n_layers` shared experts (`matrices_per_layer` matrices of `hidden_dim * model_dim` elements
// each, e.g. 2 for up+down or 3 for gate+up+down) across `world` ranks instead of TP-sharding.
// Weight storage is parameterized by quantized group size (`group_elems`, `group_bytes`), e.g.:
//   - IU4 g64 SoA: (64, 34)
//   - Q8_0 g32 SoA: (32, 34)
//   - BF16 / FP16: (1, 2)
[[nodiscard]] constexpr SharedExpertReplicationBudget estimate_shared_expert_replication_budget(
    unsigned hidden_dim,
    unsigned model_dim,
    unsigned n_layers,
    unsigned world,
    unsigned matrices_per_layer,
    unsigned group_elems,
    unsigned group_bytes) noexcept {
    SharedExpertReplicationBudget b{};
    if (world <= 1U || hidden_dim == 0U || model_dim == 0U || n_layers == 0U ||
        matrices_per_layer == 0U || group_elems == 0U || group_bytes == 0U) {
        return b;
    }
    const std::uint64_t extra_hidden = static_cast<std::uint64_t>(hidden_dim) -
                                       static_cast<std::uint64_t>(hidden_dim / world);
    const std::uint64_t extra_elems =
        static_cast<std::uint64_t>(matrices_per_layer) * extra_hidden * static_cast<std::uint64_t>(model_dim);
    const std::uint64_t groups = (extra_elems + group_elems - 1U) / group_elems;
    b.extra_elements_per_layer = extra_elems;
    b.extra_bytes_per_layer = groups * static_cast<std::uint64_t>(group_bytes);
    b.total_extra_bytes = b.extra_bytes_per_layer * static_cast<std::uint64_t>(n_layers);
    b.decode_wire_elems_saved_per_tok = static_cast<std::uint64_t>(n_layers) * static_cast<std::uint64_t>(model_dim);
    b.prefill_allreduces_eliminated = n_layers;
    return b;
}

}  // namespace strix::moe
