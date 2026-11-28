// Lane chunk trait of a Strix pack expert row (moe_core/expert_sp_chunk.hpp): every weight of every 32-column chunk of
// random SP2 / SP3 superblocks decodes bit-identically to the host reference (weight::sp::decode), for default,
// linear and random valid tables and several tensor bases; chunk geometry matches the storage layout.
#include "moe_core/expert_sp_chunk.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>

namespace {

namespace sp = strix::weight::sp;
using strix::moe_core::ExpertSpChunk;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

template <unsigned Bits>
void run(std::mt19937& rng, const std::array<std::uint8_t, 8>& table, int base) {
    using Trait = ExpertSpChunk<Bits>;
    using S = sp::Storage<Bits>;
    sp::Header h;
    h.bits = static_cast<std::uint8_t>(Bits);
    h.base = static_cast<std::int8_t>(base);
    h.table = table;
    alignas(4) std::uint8_t block[S::bytes];
    for (int rep = 0; rep < 50; ++rep) {
        unsigned codes[S::elements];
        std::uint8_t scales[S::groups];
        for (auto& c : codes) c = rng() & ((1U << Bits) - 1U);
        for (auto& s : scales) s = static_cast<std::uint8_t>(rng() & 0xffU);
        sp::pack_block<S>(codes, scales, block);
        for (unsigned g = 0; g < Trait::kGroupsPerBlock; ++g) {
            const auto chunk = Trait::load(block, g);
            const auto scaled = Trait::scaled(table.data(), chunk.scale, base);
            const auto perm = Trait::perm_table(table.data());
            const float scale = Trait::scale_value(chunk.scale, base);
            for (unsigned j = 0; j < Trait::kColumns; ++j) {
                const float want = sp::decode<S>(block, g * Trait::kColumns + j, h);
                const float got = Trait::value(chunk, scaled, j);
                check(std::memcmp(&want, &got, sizeof want) == 0, "chunk weight differs from the host reference");
                float quad[4];
                Trait::quad(chunk, perm, scale, -32.0F * scale, j / 4U, quad);
                check(std::memcmp(&want, &quad[j % 4U], sizeof want) == 0,
                      "permuted chunk weight differs from the host reference");
            }
        }
    }
}

// Every selector byte is the weight's table index (code | sign << 2 for SP3, the code for SP2), in 0..7, for all
// code bytes and sign nibbles; the permute reads byte s of {hi, lo}.
template <unsigned Bits>
void selector_exhaustive() {
    using Trait = ExpertSpChunk<Bits>;
    for (std::uint32_t b = 0; b < 256U; ++b) {
        for (std::uint32_t n = 0; n < (Bits == 3U ? 16U : 1U); ++n) {
            for (unsigned q = 0; q < Trait::kColumns / 4U; ++q) {
                typename Trait::Chunk c{};
                c.low[q / 4U] = b << (8U * (q % 4U));
                c.sign = n << (4U * q);
                const std::uint32_t sel = Trait::quad_selector(c, q);
                for (unsigned j = 0; j < 4U; ++j) {
                    const std::uint32_t want = ((b >> (2U * j)) & 3U) | (((n >> j) & 1U) << 2U);
                    check(((sel >> (8U * j)) & 0xffU) == want, "selector byte is not the table index");
                }
            }
        }
    }
    check(Trait::permute(0x07060504U, 0x03020100U, 0x04070003U) == 0x04070003U, "permute byte order");
}

}  // namespace

int main() {
    static_assert(ExpertSpChunk<3>::kChunkBytes * 4U == sp::Storage<3>::bytes);
    static_assert(ExpertSpChunk<2>::kChunkBytes * 4U == sp::Storage<2>::bytes);
    std::mt19937 rng(12345);
    selector_exhaustive<3>();
    selector_exhaustive<2>();
    for (const int base : {sp::kMinBase, -20, -3, 0, 7, sp::kMaxBase}) {
        run<3>(rng, sp::default_table<3>(), base);
        run<3>(rng, sp::linear_table<3>(), base);
        run<3>(rng, {2, 5, 9, 15, 0, 0, 0, 0}, base);
        run<3>(rng, {1, 15, 24, 30, 0, 0, 0, 0}, base);
        run<2>(rng, sp::default_table<2>(), base);
        run<2>(rng, sp::linear_table<2>(), base);
        run<2>(rng, {15, 30, 0, 0, 0, 0, 0, 0}, base);
    }
    if (failures != 0) return 1;
    std::cout << "moe_expert_sp_chunk_tests ok\n";
    return 0;
}
