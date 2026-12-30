#pragma once
// Gemma 4 two-node pipeline prefill (opt-in STRIX_G4_PAIR=1; see engine/pair.hpp for the route).
// Stage A (rank 0) runs layers [0, cut) of each prompt chunk, stage B (rank 1) layers [cut, layers) and
// everything after them, on the shared two-slot seam (strix/pair/pipe.hpp) while A computes the next
// chunk. Per-layer arithmetic is unchanged: B receives A's exact residual, its fused next-layer input norm,
// the taps rows and the unpublished K/V overlays of A's layers, and commits them like its own, so B's
// committed stream equals the single-node one byte for byte.
#include "strix/levers.hpp"
#include "strix/pair/pipe.hpp"
#include "strix/pair/window_ring.hpp"
#include "gemma4/contracts/g4_types.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace strix::gemma4::prefill {
// Opt-in window-ring prefill selector (STRIX_G4_PF_WINDOW_RING, default 0).
[[nodiscard]] inline bool window_ring_enabled() {
    const auto* v = ::strix::levers::raw("STRIX_G4_PF_WINDOW_RING");
    return v && std::string_view(v) == "1";
}
// Single-layer resident seam for strix::pair::ring::prefill. When active, DevicePrefill::pass
// executes only layer `single_layer` with LAST_KV disabled and skips final norm/head for
// non-final layers. Callers set `prepare_inputs = true` on layer 0 of a window and carry
// `x_ready` across consecutive layers of the same window.
struct WindowRingSeam {
    bool active = false;
    bool prepare_inputs = true;
    bool x_ready = false;
    std::uint32_t single_layer = 0;
};
inline WindowRingSeam window_ring_seam;
struct PairStage {
    strix::pair::Pipe* pipe = nullptr; // null: single node (no seam work at all)
    unsigned rank = 0, cut = 0;
    std::uint64_t sequence = 0;   // next chunk of this process
    std::uint64_t identity = 0;   // model + profile + build word both ranks must share
    void* queue = nullptr;        // compute queue of the pass in flight (staging copies run on it)
    double wait_ms = 0;           // stage B: time blocked on the next seam frame (A slower or wire)
    double seal_ms = 0;           // stage A: snapshot fence + slot wait (B slower or wire)
    std::vector<double> chunk_ms; // per chunk: pass wall time minus stage B's seam wait (this stage's own work)
    // STRIX_G4_PAIR_BREAKDOWN=1 (diagnostic; event timing serialises the side queue): cumulative
    // linear / attention / other device ms of this stage's passes.
    double linear_ms = 0, attention_ms = 0, other_ms = 0;
    // What stage B reads, agreed by both ranks per prompt (engine/pair.cpp session header):
    std::uint64_t pipeline_rows = 0; // frontier before the local tail (0: every row travels, the staging capacity bound)
    bool taps = true;              // stage B's request reads the five tap rows (a drafter is attached)
};
inline PairStage pair_stage; // one pipeline per process
inline constexpr std::uint64_t pair_seam_magic = 0x4734504149523032ULL; // "G4PAIR02"
// Header words (strix/pair/pipe.hpp owns [1], [40..42]).
struct PairWord {
    static constexpr std::size_t magic = 0, start = 2, rows = 3, cut = 4, identity = 5, tokens = 6, x_ready = 7, bytes = 8, frontier = 9;
};
// First row of the chunk [start, start + rows) whose K/V of producer `l` travels. A global cache keeps every
// position; a sliding ring keeps the last `window` positions (slot = position % window, kv/transactions.hip), and
// the first local tail query begins at pipeline_rows, before the anchor and possibly several scalar rows.
// Only omit rows that will have been overwritten by this handoff. Intermediate state is not a checkpoint.
// A producer that a layer at or above the cut reads (shared KV) is read by stage B during the prompt: every row travels.
inline unsigned pair_kv_first_row(const ModelConfig& c, unsigned cut, unsigned l, std::uint64_t start, unsigned rows,
                                  std::uint64_t pipeline_rows) {
    if (c.layer[l].attention != AttentionKind::sliding || pipeline_rows <= c.window) return 0U;
    for (unsigned j = cut; j < c.layers; ++j) if (c.layer[j].producer == l) return 0U;
    const auto keep = pipeline_rows - c.window; // oldest canonical slot at the handoff
    return keep <= start ? 0U : unsigned(std::min<std::uint64_t>(keep - start, rows));
}
// Seam bytes of one chunk: residual and next input norm rows, the five tap columns when stage B reads them, and the
// K/V overlay rows (pair_kv_first_row on) of every KV-producing layer below the cut. Defaults give the full seam.
inline std::size_t pair_seam_bytes(const ModelConfig& c, unsigned cut, unsigned rows, std::uint64_t start = 0,
                                   std::uint64_t pipeline_rows = 0, bool taps = true) {
    std::size_t floats = std::size_t(rows) * c.hidden * (taps ? 2 + 5 : 2);
    for (unsigned l = 0; l < cut && l < c.layers; ++l)
        if (c.layer[l].producer == l)
            floats += 2ULL * (rows - pair_kv_first_row(c, cut, l, start, rows, pipeline_rows)) * c.kv_heads * c.layer[l].head_dim;
    return floats * sizeof(float);
}
// Check the received extent before Pipe allocates or copies a frame. The
// independently scheduled local pass also checks the token hash on acquire.
struct PairFramePlan {
    const ModelConfig& config;
    unsigned cut;
    std::size_t chunk, count;
    std::uint64_t frontier, identity;
    bool taps;
    [[nodiscard]] std::size_t validate(const strix::pair::PipeHeader& h, std::uint64_t sequence) const {
        using W = PairWord;
        if (h[W::magic] != pair_seam_magic || h[1] != sequence || h[42] != 3U || h[41] != count ||
            h[W::cut] != cut || h[W::identity] != identity || h[W::frontier] != frontier ||
            sequence >= count || h[W::start] != sequence * chunk || h[W::start] >= frontier ||
            h[W::rows] != std::min<std::uint64_t>(chunk, frontier - h[W::start]) || h[W::x_ready] > 1U ||
            h[W::bytes] != pair_seam_bytes(config, cut, unsigned(h[W::rows]), h[W::start], frontier, taps))
            throw std::runtime_error("gemma4 pair seam header mismatch (model, profile, cut, prompt or chunk)");
        return std::size_t(h[W::bytes]);
    }
};
} // namespace strix::gemma4::prefill
