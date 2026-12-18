#pragma once
// Placement of the resident ERNIE weight images (backend-neutral; src/ernie/hip/device_weights.hpp binds the device
// allocation). One device allocation per image put ~17,000 allocator calls (22 MoE layers x 256 experts x 3
// projections) into a rank's load; under the default HSA fragment allocator that overhead exhausted a 124 GiB UMA node.
//   * images up to kDirectBytes share slabs of PackSlabArena::kSlabBytes (the shared slab arena,
//     strix/core/pack_residency.hpp): every image starts on a PackSlabArena::kAlign (256-byte) boundary, as a
//     per-image device allocation did, and takes the first slab with room;
//   * a larger image gets its own allocation (a slab never strands a tail behind a large image);
//   * a zero-byte image takes one aligned unit (an address of its own, as the 1-byte allocation it replaced).
// Only addresses move: the bytes of every image are unchanged. Images live until the owner frees every allocation.
#include "strix/core/pack_residency.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strix::ernie {

class WeightSlabs {
public:
    using Arena = core::PackSlabArena;
    static constexpr std::uint64_t kSlabBytes = Arena::kSlabBytes;
    static constexpr std::uint64_t kAlign = Arena::kAlign;
    static constexpr std::uint64_t kDirectBytes = kSlabBytes / 2U;

    // Address of an image of `bytes`. `allocate(n)` is the backend allocation of n bytes (nonzero address, aligned to
    // at least kAlign; the caller owns and frees it); it is called for a new slab or a direct image only.
    template <class Allocate>
    std::uintptr_t place(std::uint64_t bytes, Allocate&& allocate) {
        const auto need = Arena::align_up(bytes == 0U ? 1U : bytes);
        std::uintptr_t at = 0U;
        if (need > kDirectBytes) {
            at = allocate(bytes);
            if (at == 0U) throw std::runtime_error("weight slabs: direct allocation returned null");
            ++direct_;
            direct_bytes_ += bytes;
        } else {
            at = arena_.take(need);
            if (at == 0U) {  // no slab has room: open one
                const std::uintptr_t base = allocate(kSlabBytes);
                if (base == 0U) throw std::runtime_error("weight slabs: slab allocation returned null");
                arena_.add(base, kSlabBytes);
                at = arena_.take(need);
                if (at == 0U) throw std::logic_error("weight slabs: no room in a new slab");
            }
        }
        requested_ += bytes;
        return at;
    }

    // Bytes the images asked for (the image sizes, unaligned).
    [[nodiscard]] std::uint64_t requested_bytes() const noexcept { return requested_; }
    // Bytes the backend holds for them: every slab plus every direct image.
    [[nodiscard]] std::uint64_t held_bytes() const noexcept { return arena_.held() + direct_bytes_; }
    [[nodiscard]] std::size_t slabs() const noexcept { return arena_.slabs(); }
    [[nodiscard]] std::size_t direct() const noexcept { return direct_; }

private:
    Arena arena_;
    std::uint64_t requested_ = 0, direct_bytes_ = 0;
    std::size_t direct_ = 0;
};

} // namespace strix::ernie
