#include "core/q4_texture_layout.hpp"
#include "core/weight_decode.hpp"
#include "core/work_submission.hpp"
#include "strix/hip/arch.hpp"

#include <array>
#include <bit>
#include <cstdio>
#include <limits>
#include <vector>

using namespace strix::core;
namespace decode = strix::core::weight_decode;

static bool texture_layout() {
    using Storage = decode::Q4TextureLayout::Storage;
    constexpr decode::Q4TextureLayout layout{256U, 3U};
    std::vector<std::uint8_t> packed(layout.rows * layout.packed_row_bytes());
    std::vector<std::uint32_t> image(layout.words());
    constexpr std::array<std::uint16_t, 6> scales{0x0000U, 0x8000U, 0x0001U, 0xbc00U, 0x7bffU, 0x3555U};
    for (unsigned r = 0; r < layout.rows; ++r) {
        auto* row = packed.data() + r * layout.packed_row_bytes();
        for (unsigned b = 0; b < layout.inputs / Storage::elements; ++b) {
            auto* block = row + b * Storage::bytes;
            for (unsigned i = 0; i < Storage::low_bytes; ++i) {
                const unsigned even = (i + 3U * b + 5U * r) % 16U;
                const unsigned odd = (9U * i + 7U * b + r) % 16U;
                block[i] = static_cast<std::uint8_t>(even | odd << 4U);
            }
            for (unsigned j = 0; j < Storage::groups; ++j) {
                const auto h = scales[(r + 2U * b + j) % scales.size()];
                block[Storage::scale_offset + 2U * j] = static_cast<std::uint8_t>(h);
                block[Storage::scale_offset + 2U * j + 1U] = static_cast<std::uint8_t>(h >> 8U);
            }
        }
    }
    if (!decode::pack_q4_texture(layout, packed, image)) return false;
    for (unsigned r = 0; r < layout.rows; ++r) {
        const auto* row = packed.data() + r * layout.packed_row_bytes();
        for (unsigned k = 0; k < layout.inputs; k += 16U) {
            const decode::Chunk<decode::Format::q4_g64> incumbent(row, k);
            const auto* block = row + k / Storage::elements * Storage::bytes;
            const auto h = Storage::scale_bits(block, k % Storage::elements / Storage::group);
            for (unsigned e = 0; e < 16U; ++e) {
                const unsigned col = k + e;
                const int code = decode::q4_texture_code(image[r * layout.words_per_row() + col / 4U], col % 4U);
                if (code != Storage::code(block, col % Storage::elements)) return false;
                const float value = decode::half_scale(h, decode::HalfScale::hardware) * static_cast<float>(code);
                if (std::bit_cast<std::uint32_t>(value) != std::bit_cast<std::uint32_t>(incumbent.at(e))) return false;
            }
        }
    }
    return !decode::pack_q4_texture({127U, 4U}, packed, image) &&
           !decode::pack_q4_texture(layout, std::span(packed).first(packed.size() - 1U), image) &&
           !decode::pack_q4_texture(layout, packed, std::span(image).first(image.size() - 1U));
}

static bool submission() {
    using Queues = WeightCopyQueues;
    static_assert(resolve_weight_copy_queues(false, true, 2) == Queues::single);
    static_assert(resolve_weight_copy_queues(true, false, 2) == Queues::single);
    static_assert(resolve_weight_copy_queues(true, true, 1) == Queues::single);
    static_assert(resolve_weight_copy_queues(true, true, 2) == Queues::dual);
    static_assert(weight_copy_lane(Queues::single, 2) == 0U);
    static_assert(weight_copy_lane(Queues::dual, 1) == 0U && weight_copy_lane(Queues::dual, 2) == 1U);
    WeightCopyRange a, b, c;
    if (!a.include(64U, 64U) || !b.include(128U, 64U) || a.overlaps(b) || a.overlaps(c) ||
        !c.include(127U, 2U) || !c.overlaps(a) || !c.overlaps(b) ||
        c.include(std::numeric_limits<std::uintptr_t>::max(), 1)) return false;
    static_assert(bounded_tile_grid(100, 16, 2, 96) == 3U);
    static_assert(bounded_tile_grid(100, 64, 2, 96) == 1U);
    static_assert(bounded_tile_grid(2, 16, 1, 96) == 2U);
    static_assert(bounded_tile_grid(100, 16, 1, 0) == 100U);
    // Bounded grid budget: four CTAs per WGP, two per CU. gfx1151 (20 WGPs = 40 CUs) keeps its 80 resident blocks.
    constexpr auto strix_halo = strix::hip::arch::processor_units_from("gfx1151", 20U);
    static_assert(bounded_grid_resident_blocks(strix_halo.workgroup_processors) == 80U);
    static_assert(bounded_grid_resident_blocks(strix_halo.workgroup_processors) == 2U * strix_halo.compute_units);
    static_assert(bounded_grid_resident_blocks(0U) == 0U && bounded_tile_grid(100, 16, 2, bounded_grid_resident_blocks(0U)) == 100U);
    static_assert(bounded_tile_grid(100, 16, 2, bounded_grid_resident_blocks(strix_halo.workgroup_processors)) == 3U);
    for (unsigned live : {0U, 1U, 6U, 7U, 16U, 31U, 33U}) {
        constexpr unsigned bound = 31U;
        const auto grid = bounded_tile_grid(bound, 16, 2, 190);
        std::array<unsigned, bound> visits{};
        for (unsigned lane = 0; lane < grid; ++lane)
            for (unsigned tile = lane; tile < bound && tile < live; tile += grid)
                ++visits[tile];
        for (unsigned tile = 0; tile < bound; ++tile)
            if (visits[tile] != (tile < live ? 1U : 0U)) return false;
    }
    return true;
}

int main() {
    if (!texture_layout() || !submission()) {
        std::fputs("HIP hardware host contract FAILED\n", stderr);
        return 1;
    }
    std::puts("HIP hardware host contract PASS");
}
