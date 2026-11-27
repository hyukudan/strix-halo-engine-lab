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
            for (unsigned j = 0; j < Trait::kColumns; ++j) {
                const float want = sp::decode<S>(block, g * Trait::kColumns + j, h);
                const float got = Trait::value(chunk, scaled, j);
                check(std::memcmp(&want, &got, sizeof want) == 0, "chunk weight differs from the host reference");
            }
        }
    }
}

}  // namespace

int main() {
    static_assert(ExpertSpChunk<3>::kChunkBytes * 4U == sp::Storage<3>::bytes);
    static_assert(ExpertSpChunk<2>::kChunkBytes * 4U == sp::Storage<2>::bytes);
    std::mt19937 rng(12345);
    for (const int base : {-20, -3, 0, 7}) {
        run<3>(rng, sp::default_table<3>(), base);
        run<3>(rng, sp::linear_table<3>(), base);
        run<3>(rng, {2, 5, 9, 15, 0, 0, 0, 0}, base);
        run<2>(rng, sp::default_table<2>(), base);
        run<2>(rng, sp::linear_table<2>(), base);
    }
    if (failures != 0) return 1;
    std::cout << "moe_expert_sp_chunk_tests ok\n";
    return 0;
}
