// Two-node prompt pipeline seam (src/gemma4/prefill/pair.hpp): which K/V rows travel, and the invariant that the
// rows kept on stage A never change stage B's committed sliding rings (slot = position % window,
// src/gemma4/kv/transactions.hip). Host only.
#include "test.hpp"
#include "gemma4/prefill/pair.hpp"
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
} // namespace

int main() {
    try {
        const auto c = e4b();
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
