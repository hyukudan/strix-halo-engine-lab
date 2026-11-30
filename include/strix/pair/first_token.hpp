#pragma once
// Two-rank first-token driver over the shared layer pipeline: a pair hello that binds assets, geometry, numerics
// and prompt, the shared prefill pipe, and the first greedy decode relay. The model supplies the geometry and its
// device hooks; a fresh device session is required after any failure (the link is aborted).
#include "strix/dist/transport.hpp"
#include "strix/pair/executable_identity.hpp"
#include "strix/pair/handshake.hpp"
#include "strix/pair/layer_pipeline.hpp"
#include "strix/weight/levers.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>

namespace strix::pair::layers {

struct FirstTokenSpec {
    std::uint32_t protocol{}, cut{}, layers{}, context{}, prefill_rows{}, vocab{};
    std::size_t row_bytes{};
    // Device architecture the hello binds with the executable digest ("cpu" for the host path); required.
    std::string_view gpu_arch{};
    // Names of the contract slots reported on a hello mismatch (see first_token_contract).
    static constexpr std::array<std::string_view, 7> kFields{
        "layer cut", "layer count", "activation row bytes", "context", "prefill width",
        "numeric or prompt identity", "prompt length"};
};

struct FirstTokenOps {
    decltype(StageOps::range) forward;
    decltype(StageOps::seam) seam;
    std::function<void()> fence;
    std::function<std::uint32_t()> top;
};

// The pair hello of a two-rank prefill: both ranks verify the same executable, asset digest, geometry, numeric identity
// and prompt before any activation is sent. Returns the seam identity (assets, numerics, layout, prompt).
[[nodiscard]] inline std::uint64_t pair_prefill_hello(std::uint32_t rank, std::span<const std::uint32_t> prompt,
    const FirstTokenSpec& spec, std::string_view asset_sha256, std::string_view numeric_identity, dist::Transport& link) {
    const auto digest = weight::digest_from_hex(asset_sha256);
    const auto valid_token = [&](std::uint32_t id) { return id < spec.vocab; };
    if (rank >= 2U || !link.supports_peer_abort())
        throw std::invalid_argument("pair first token: a two-rank plan and an abortable link are required");
    if (prompt.empty() || prompt.size() > spec.context || !std::ranges::all_of(prompt, valid_token) ||
        digest.bytes == std::array<std::uint8_t, 32>{} || numeric_identity.empty())
        throw std::invalid_argument("pair first token: invalid prompt, identity or device hooks");
    const std::array<std::uint32_t, 5> layout{spec.cut, spec.layers, static_cast<std::uint32_t>(spec.row_bytes),
                                              spec.context, spec.prefill_rows};
    const auto assets = fnv(14695981039346656037ULL, asset_sha256);
    const auto identity = fnv(fnv(fnv(assets, numeric_identity), layout), prompt);
    PairHello hello;
    hello.protocol = spec.protocol;
    hello.rank = rank;
    hello.executable_sha256 = executable_identity().bytes;
    set_gpu_arch(hello, spec.gpu_arch);
    hello.model_sha256 = digest.bytes;
    hello.context = spec.context;
    hello.max_rows = spec.prefill_rows;
    hello.placement = spec.cut;
    hello.contract = {spec.cut, spec.layers, spec.row_bytes, spec.context, spec.prefill_rows, identity, prompt.size()};
    (void)exchange_hello(hello, [&](std::span<const std::byte> out, std::span<std::byte> in) {
        link.exchange(out, in);
    }, FirstTokenSpec::kFields);
    return identity;
}

namespace detail {
inline void check_pair_placement(const Placement& placement, std::uint32_t rank, const FirstTokenSpec& spec) {
    if (placement.stage != rank || placement.cuts.size() != 3U || placement.cuts[1] != spec.cut)
        throw std::invalid_argument("pair first token: the placement does not match the rank and cut");
}
inline StageOps pair_stage_ops(const Placement& placement, const FirstTokenOps& ops, std::size_t row_bytes) {
    StageOps prefill_ops;
    prefill_ops.forward = [first = placement.first(), last = placement.last(), forward = ops.forward](
                              std::span<const std::uint32_t> ids, const Window& window, bool head) {
        forward(ids, window, first, last, head);
    };
    prefill_ops.seam = ops.seam;
    prefill_ops.fence = ops.fence;
    prefill_ops.row_bytes = row_bytes;
    return prefill_ops;
}
} // namespace detail

// Both ranks verify the same asset digest, geometry, numeric identity and prompt before any activation is sent.
[[nodiscard]] inline std::uint32_t first_token(const Placement& placement, std::uint32_t rank,
    std::span<const std::uint32_t> prompt, const FirstTokenSpec& spec, std::string_view asset_sha256,
    std::string_view numeric_identity, dist::Transport& link, const FirstTokenOps& ops) {
    try {
        const auto valid_token = [&](std::uint32_t id) { return id < spec.vocab; };
        if (!ops.forward || !ops.seam || !ops.fence || (placement.head() && !ops.top))
            throw std::invalid_argument("pair first token: invalid prompt, identity or device hooks");
        const auto identity = pair_prefill_hello(rank, prompt, spec, asset_sha256, numeric_identity, link);
        const Link channel{
            [&](std::span<const std::byte> bytes) { link.send(bytes); },
            [&](std::span<std::byte> bytes) { link.receive(bytes); }};
        detail::check_pair_placement(placement, rank, spec);
        const auto prefill_ops = detail::pair_stage_ops(placement, ops, spec.row_bytes);
        (void)prefill_two_stage(placement, prompt, spec.prefill_rows, identity, link, prefill_ops, PipeOptions{}, {},
                                "pair first token: prefill pipe failed");

        DecodeOps first;
        first.row_bytes = spec.row_bytes;
        const auto token = placement.head() ? ops.top() : 0U;
        if (!valid_token(token)) throw std::runtime_error("pair first token: first token is out of vocabulary");
        const auto result = decode(placement, token, 1U, placement.embeds() ? nullptr : &channel,
                                   placement.head() ? nullptr : &channel, first).ids.front();
        if (!valid_token(result)) throw std::runtime_error("pair first token: peer relayed an out-of-vocabulary token");
        return result;
    } catch (...) {
        link.abort("pair first token: session failed");
        throw;
    }
}

// Disaggregated placement "prefill on the pair, decode on one rank": the same hello and two-stage prefill, then every
// stage's visit/layer state goes once to `decoder` (relay_state); the decoder holds the whole model and continues alone
// at single-rank cost (no per-token hop). tail_rows: the one-node chunk tail rule (layers::windows), so the pipeline
// runs the one-node windows. On the decoder: the first token and the counters; on the other rank token = 0 (done).
struct PrefillRelayResult {
    std::uint32_t token = 0;
    PrefillStats prefill;
    RelayStats relay;
};
[[nodiscard]] inline PrefillRelayResult prefill_relay(const Placement& placement, std::uint32_t rank, std::uint32_t decoder,
    std::span<const std::uint32_t> prompt, const FirstTokenSpec& spec, std::uint32_t tail_rows, std::string_view asset_sha256,
    std::string_view numeric_identity, dist::Transport& link, const FirstTokenOps& ops, const RelayOps& relay,
    PipeOptions pipe_options = {}, std::function<std::shared_ptr<PipeStaging>()> staging = {}) {
    try {
        if (!ops.forward || !ops.seam || !ops.fence || (placement.head() && !ops.top) || !relay.save ||
            (placement.stage == decoder && !relay.load) || decoder >= 2U)
            throw std::invalid_argument("pair prefill relay: invalid decoder or device hooks");
        const auto identity = pair_prefill_hello(rank, prompt, spec, asset_sha256, numeric_identity, link);
        detail::check_pair_placement(placement, rank, spec);
        const auto prefill_ops = detail::pair_stage_ops(placement, ops, spec.row_bytes);
        PrefillRelayResult out;
        out.prefill = prefill_two_stage(placement, prompt, spec.prefill_rows, identity, link, prefill_ops,
                                        std::move(pipe_options), std::move(staging),
                                        "pair prefill relay: prefill pipe failed", tail_rows);
        const auto token = placement.head() ? ops.top() : 0U;
        if (token >= spec.vocab) throw std::runtime_error("pair prefill relay: first token is out of vocabulary");
        const Link channel{
            [&](std::span<const std::byte> bytes) { link.send(bytes); },
            [&](std::span<std::byte> bytes) { link.receive(bytes); }};
        out.relay = relay_state(placement, decoder, token, placement.embeds() ? nullptr : &channel,
                                placement.head() ? nullptr : &channel, relay);
        out.token = placement.stage == decoder ? out.relay.token : 0U;
        if (out.token >= spec.vocab) throw std::runtime_error("pair prefill relay: peer relayed an out-of-vocabulary token");
        return out;
    } catch (...) {
        link.abort("pair prefill relay: session failed");
        throw;
    }
}

} // namespace strix::pair::layers
