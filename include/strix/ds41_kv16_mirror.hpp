#pragma once
// DS41 prefill, FAST lever ds41-attn-bf16flash-v1: what a sequence's BF16 mirror of the compressed KV entries holds.
//
// A flash layer with compressed keys reads them from the sequence's kv16 buffer: entry e of the mirror is the BF16
// image of entry e of the KV SOURCE layer's cache (flash_mirror_kernel, a pure function of that entry's bytes). The
// checkpoint has four KV sources (layers 2, 8, 14, 20) and 38 layers that read compressed keys; the prefill used to
// convert the source's entries again on every one of those layers. The mirror stays valid for as long as
//   - it was written from the same source layer,
//   - over the same entries [0, entries), and
//   - no entry of that source's cache was written since (its compressor, entries received from the peer rank, a zero
//     of a fresh sequence, an imported state).
// This record tracks exactly that, per sequence (the solo sequence and every member of a group pass own a mirror).
// It never describes the window ring's mirror (ring16): that one is per layer and is written with the ring.
//
// Reuse changes launches only: a held mirror's bytes are the bytes the conversion would write again, so every flash
// result is bit for bit the one of the per-layer conversion. STRIX_DS41_PREFILL_KV16_REUSE=0 keeps that conversion.
#include <cstdint>

namespace strix::ds41 {

struct Kv16Mirror {
    std::int32_t source = -1;   // the KV source layer whose entries the mirror holds (-1: nothing)
    std::uint32_t entries = 0;  // entries [0, entries) of it

    constexpr void invalidate() noexcept {
        source = -1;
        entries = 0;
    }
    // An entry of `layer`'s compressed cache is (about to be) written: a mirror of that layer is stale.
    constexpr void source_written(std::int32_t layer) noexcept {
        if (source == layer) invalidate();
    }
    // A layer needs entries [0, n) of `layer` in the mirror. True: the caller converts them now (the mirror then holds
    // them); false: the mirror already holds exactly them. reuse == false always converts (the per-layer form).
    [[nodiscard]] constexpr bool claim(std::int32_t layer, std::uint32_t n, bool reuse) noexcept {
        if (reuse && layer >= 0 && source == layer && entries == n) return false;
        source = layer;
        entries = n;
        return true;
    }
};

}  // namespace strix::ds41
