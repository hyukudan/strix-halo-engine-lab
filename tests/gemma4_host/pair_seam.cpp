// Two-node prompt pipeline seam (src/gemma4/prefill/pair.hpp): which K/V rows travel, and the invariant that the
// rows kept on stage A never change stage B's committed sliding rings (slot = position % window,
// src/gemma4/kv/transactions.hip). Host only.
#include "test.hpp"
#include "gemma4/prefill/pair.hpp"
#include "gemma4/engine/coordinator.hpp"
#include "strix/attn/partial_kv_commit.hpp"
#include <array>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {
using namespace strix::gemma4;
// The accepted E4B geometry (models/nemotron-3.5-bolt-e4b.toml): every 6th layer global (head dim 512), layers
// [0, 24) produce their own K/V, later layers read producer 22 (sliding) or 23 (global).
ModelConfig e4b() {
    ModelConfig c;
    c.hidden = 2560; c.layers = 42; c.kv_heads = 2; c.window = 512;
    for (std::uint32_t l = 0; l < c.layers; ++l) {
        LayerConfig layer;
        const bool global = l % 6 == 5;
        layer.attention = global ? AttentionKind::global : AttentionKind::sliding;
        layer.head_dim = global ? 512 : 256;
        layer.producer = l < 24 ? l : (global ? 23 : 22);
        c.layer.push_back(layer);
    }
    return c;
}
// Chunks of `chunk` rows over a prompt of `prompt` rows (the last one shorter).
std::vector<std::pair<std::uint64_t, unsigned>> chunks(std::uint64_t prompt, unsigned chunk) {
    std::vector<std::pair<std::uint64_t, unsigned>> out;
    for (std::uint64_t at = 0; at < prompt; at += chunk) out.emplace_back(at, unsigned(std::min<std::uint64_t>(chunk, prompt - at)));
    return out;
}
void ring_invariant(const ModelConfig& c, unsigned cut, std::uint64_t prompt, unsigned chunk) {
    for (unsigned l = 0; l < cut; ++l) {
        if (c.layer[l].producer != l || c.layer[l].attention != AttentionKind::sliding) continue;
        // One node: every position lands in its slot in order. Pair: rows before pair_kv_first_row are not sent and
        // stage B commits whatever its overlay held (stale, -1 here) into the same slots.
        std::vector<std::int64_t> one(c.window, -2), pair(c.window, -2);
        for (const auto& [start, rows] : chunks(prompt, chunk)) {
            const auto first = prefill::pair_kv_first_row(c, cut, l, start, rows, prompt);
            CHECK(first <= rows);
            for (unsigned r = 0; r < rows; ++r) {
                const auto p = start + r;
                one[p % c.window] = std::int64_t(p);
                pair[p % c.window] = r < first ? -1 : std::int64_t(p);
            }
        }
        CHECK(one == pair);
    }
}
// Stop at the real pipeline handoff. The local prompt tail must read this state
// before it has written even one of the remaining prompt tokens.
void handoff(const ModelConfig& c, unsigned cut, std::size_t prompt, unsigned chunk) {
    using Slot = std::array<std::uint64_t, 3>; // absolute tag, K and V witnesses
    std::vector<std::pair<std::size_t, unsigned>> pieces;
    std::size_t frontier = 0;
    while (const auto n = engine::prompt_chunk_rows(prompt, frontier, frontier, chunk)) {
        pieces.emplace_back(frontier, unsigned(n));
        frontier += n;
    }
    const auto plan = engine::prompt_prefix(prompt, chunk);
    CHECK(plan.chunks == pieces.size() && plan.rows == frontier);
    if (prompt == 1033 && chunk == 512) CHECK(frontier == 1024 && pieces.size() == 2);
    for (unsigned l = 0; l < cut; ++l) {
        if (c.layer[l].producer != l) continue;
        const bool ring = c.layer[l].attention == AttentionKind::sliding;
        const std::size_t slots = ring ? c.window : prompt;
        std::vector<Slot> reference(slots), peer(slots);
        for (const auto& [start, rows] : pieces) {
            const auto first = prefill::pair_kv_first_row(c, cut, l, start, rows, plan.rows);
            CHECK(first <= rows);
            const bool shared = std::any_of(c.layer.begin() + cut, c.layer.end(),
                [l](const auto& layer) { return layer.producer == l; });
            if (!ring || shared) CHECK(first == 0);
            strix::attn::PartialKvCommit coverage;
            if (first) coverage.omit(l, first, plan.rows);
            const auto sent = coverage.range(l, rows);
            CHECK(sent.first == first && sent.rows == rows - first);
            CHECK(coverage.range(l, first).rows == 0);
            CHECK(coverage.range(c.layers, rows).rows == rows);
            if (first) CHECK(coverage.complete_at() == frontier);
            for (unsigned r = 0; r < rows; ++r) {
                const auto p = start + r;
                const Slot value{p, (p + 1) * (l + 1), ~std::uint64_t(p + l)};
                reference[p % slots] = value;
                if (r >= sent.first) peer[p % slots] = value;
                else CHECK(peer[p % slots] != value); // no tag published over an absent payload
            }
        }
        // P=1033 with cut 12 used to omit 513..520 from the first local read.
        for (auto p = ring && frontier >= slots ? frontier - slots + 1 : 0U; p < frontier; ++p)
            CHECK(peer[p % slots] == reference[p % slots]);
        CHECK(peer == reference); // includes the oldest row needed by a checkpoint
    }
}
void frame_checks(const ModelConfig& c) {
    using W=prefill::PairWord;
    for (const bool taps : {false,true}) {
        const prefill::PairFramePlan plan{c,12U,512U,2U,1024U,0x1234ULL,taps};
        strix::pair::PipeHeader h{};
        h[W::magic]=prefill::pair_seam_magic; h[1]=1; h[41]=2; h[42]=3;
        h[W::start]=512; h[W::rows]=512; h[W::cut]=12; h[W::identity]=0x1234ULL;
        h[W::x_ready]=1; h[W::frontier]=1024;
        h[W::bytes]=prefill::pair_seam_bytes(c,12,512,512,1024,taps);
        CHECK(plan.validate(h,1)==h[W::bytes]);
        for (auto index : std::array<std::size_t,10>{0,1,2,3,4,5,7,8,9,41}) {
            auto bad=h; ++bad[index];
            refuses([&]{(void)plan.validate(bad,1);});
        }
        auto bad=h;bad[42]=2;
        refuses([&]{(void)plan.validate(bad,1);});
        // The old P-1 retention calculation undercounts the second frame.
        bad=h;bad[W::bytes]=prefill::pair_seam_bytes(c,12,512,512,1032,taps);
        refuses([&]{(void)plan.validate(bad,1);});
        refuses([&]{(void)plan.validate(h,0);});
    }
}
} // namespace

int main() {
    try {
        const auto c = e4b();
        frame_checks(c);
        handoff(c, 12, 1033, 512);
        for (unsigned cut : {1U, 12U, 23U, 24U, 30U, 41U})
            for (unsigned chunk : {17U, 64U, 512U, 1024U})
                for (unsigned k : {2U, 3U, 5U})
                    for (unsigned extra = 1; extra <= 10; ++extra)
                        handoff(c, cut, k * chunk + extra, chunk);
        const std::uint64_t full_row = 4ULL * (2560 * 7 + 2 * 2 * (18 * 256 + 3 * 512));
        // Defaults: the full seam (the staging capacity bound), as before this change.
        CHECK(prefill::pair_seam_bytes(c, 21, 512) == 512 * full_row);
        for (const std::uint64_t prompt : {100ULL, 512ULL, 700ULL, 2048ULL, 8192ULL, 32500ULL})
            for (const unsigned chunk : {64U, 512U}) ring_invariant(c, 21, prompt, chunk);
        // Shared KV: with the cut above 24, stage B's layers read producers 22 and 23 during the prompt: every row.
        for (const auto& [start, rows] : chunks(8192, 512)) {
            CHECK(prefill::pair_kv_first_row(c, 30, 22, start, rows, 8192) == 0);
            CHECK(prefill::pair_kv_first_row(c, 30, 23, start, rows, 8192) == 0);
            CHECK(prefill::pair_kv_first_row(c, 21, 5, start, rows, 8192) == 0); // global: every position is kept
        }
        // Bytes per prompt at cut 21 without taps: outside the last window a row carries the residual and norm rows
        // and the three global producers' K/V; the last window adds the eighteen sliding producers.
        const std::uint64_t lean_row = 4ULL * (2560 * 2 + 2 * 2 * 3 * 512), window_row = 4ULL * 2 * 2 * 18 * 256;
        for (const std::uint64_t prompt : {2048ULL, 8192ULL, 32500ULL}) {
            std::uint64_t total = 0;
            for (const auto& [start, rows] : chunks(prompt, 512)) total += prefill::pair_seam_bytes(c, 21, rows, start, prompt, false);
            CHECK(total == prompt * lean_row + 512 * window_row);
            std::cout << "seam bytes per prompt " << prompt << ": " << total << " (full " << prompt * full_row << ")\n";
        }
        // A prompt inside one window keeps every row; taps add five hidden rows per row.
        CHECK(prefill::pair_seam_bytes(c, 21, 300, 0, 300, true) == 300 * full_row);
        std::cout << "gemma4 pair seam tests passed\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
