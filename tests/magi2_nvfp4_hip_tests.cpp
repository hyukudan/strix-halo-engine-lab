#include "strix/models/magi2/magi2_nvfp4_hip.hpp"
#include "strix/lowprec/nvfp4_high_even_view.hpp"
#include <bit>
#include <cstdio>
#include <limits>

using namespace strix::magi2;
using namespace strix::magi2::nvfp4_hip;
static_assert(Traits::wave == 32 && Traits::threads == 128 && Traits::tile == Traits::group);
static_assert(gate_elements == 4096 * 512 && down_elements == 512 * 2048);
static_assert(slot_bytes == 1769472 && secondary_bytes == 8 && expert_bytes == 1769480);
static_assert(expert_instances == 36 * 4096 && bank_bytes == expert_instances * expert_bytes);
static_assert(slot_offsets == std::array<Bytes, 5>{0, 1048576, 1179648, 1703936, 1769472});

static void exact(float got, float expected) {
    if (std::bit_cast<std::uint32_t>(got) != std::bit_cast<std::uint32_t>(expected))
        throw std::runtime_error("NVFP4 bit mismatch");
}

static void test_groups() {
    constexpr float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    std::uint8_t pairs[8];
    float out[16];
    for (unsigned b = 0; b <= 126; ++b) {
        const float scale = b < 8 ? static_cast<float>(b) / 512.f : std::ldexp(1.f + static_cast<float>(b % 8) / 8.f, int(b / 8) - 7);
        for (unsigned p = 0; p < 256; ++p) {
            std::fill_n(pairs, 8, static_cast<std::uint8_t>(p));
            for (float s : {1.f, 0.1234567f}) {
                Traits::expand(pairs, static_cast<std::uint8_t>(b), s, out);
                for (unsigned i = 0; i < 16; ++i) {
                    const unsigned code = i % 2 ? p % 16 : p / 16;
                    exact(out[i], ((code >= 8 ? -mag[code % 8] : mag[code]) * scale) * s);
                }
            }
        }
    }
}

alignas(16) static std::uint8_t test_slot[slot_bytes];
static constexpr float secondary[] = {0.00314159f, 1.00000011920928955078125f};

template<bool Gate>
static void test_plane() {
    using P = Plane<Gate>;
    constexpr unsigned j = Gate ? 0 : 2;
    constexpr unsigned n = Gate ? 4096 : 512, k = Gate ? 512 : 2048;
    static_assert(P::rows == n && P::inner == k);
    const auto plane = P::bind(test_slot, secondary);
    const strix::lowprec::Nvfp4HighEvenView ref{
        1, n, k, {test_slot + slot_offsets[j], span_bytes[j]},
        {test_slot + slot_offsets[j+1], span_bytes[j+1]}, {secondary + j/2, 1}};
    float tile[256];
    for (unsigned r = 0; r < n; r += 16)
        for (unsigned col = 0; col < k; col += 16) {
            plane.unpack_tile(r / 16, col / 16, tile);
            for (unsigned i = 0; i < 256; ++i)
                exact(tile[i], ref.at(0, r + i / 16, col + i % 16));
        }
}

static void test_invalid() {
    auto plane = Plane<true>::bind(test_slot, secondary);
    float tile[256];
    auto reject = [&] {
        try { plane.unpack_tile(0, 0, tile); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("accepted invalid scale");
    };
    auto& block = test_slot[slot_offsets[1]];
    for (unsigned b = 127; b < 256; ++b) {
        block = static_cast<std::uint8_t>(b);
        reject();
    }
    block = 56;
    for (float s : {0.f, -1.f, std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::quiet_NaN()}) {
        plane.secondary = s;
        reject();
    }
}

int main() {
    test_groups();
    std::uint32_t state = 123;
    for (unsigned j = 0; j < 4; ++j)
        for (Bytes i = slot_offsets[j]; i < slot_offsets[j+1]; ++i) {
            state = state * 1664525u + 1013904223u;
            test_slot[i] = static_cast<std::uint8_t>((state >> 16) % (j % 2 ? 127 : 256));
        }
    test_plane<true>();
    test_plane<false>();
    test_invalid();
    std::puts("MAGI-2 NVFP4 CPU tests passed");
}
