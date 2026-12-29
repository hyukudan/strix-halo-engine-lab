#include <strix/core/q8_1_dispatch.hpp>
#include <strix/moe/w2_column_policy.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>

namespace {
void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "contract failure at line %d\n", line);
        std::exit(1);
    }
}
#define CHECK(expr) check((expr), __LINE__)

void dispatch() {
    using namespace strix::core::act_q8_1;
    for (unsigned t : {3U, 4U}) {
        const CompactTile valid{t, 64, 9, 32, {4096, 306}, {8192, t * 256},
                                {12288, t * 64}, {16384, t * 4}, {20480, t * 36}};
        const auto expected = t == 3 ? Route::t3 : Route::t4;
        CHECK(select_iu4_g64(valid) == expected);
        for (auto member : {&CompactTile::weights, &CompactTile::input, &CompactTile::codes,
                            &CompactTile::scales, &CompactTile::output}) {
            auto bad = valid;
            --(bad.*member).bytes;
            CHECK(select_iu4_g64(bad) == Route::exact);
            bad = valid;
            ++(bad.*member).address;
            CHECK(select_iu4_g64(bad) == Route::exact);
            (bad.*member).address = 0;
            CHECK(select_iu4_g64(bad) == Route::exact);
        }
        auto tile = valid;
        tile.input = {};
        tile.prequantized = true;
        CHECK(select_iu4_g64(tile) == expected);
        tile = valid;
        for (unsigned n : {0U, 1U, 2U, 5U, 8U}) {
            tile.tokens = n;
            CHECK(select_iu4_g64(tile) == Route::exact);
        }
        tile = valid;
        tile.rows = 0;
        CHECK(select_iu4_g64(tile) == Route::exact);
        tile = valid;
        tile.wave_size = 64;
        CHECK(select_iu4_g64(tile) == Route::exact);
        tile = valid;
        for (unsigned k : {0U, 32U, 63U, 0xffffffc0U}) {
            tile.k = k;
            CHECK(select_iu4_g64(tile) == Route::exact);
        }
        CHECK((!Buffer{UINTPTR_MAX - 15, 64}.fits(64, 16)));
    }
}

void wave32() {
    using namespace strix::moe;
    std::array<float, 32> x{};
    x[0] = -0.0f;
    CHECK(w2_activity(x) == 0);
    x[31] = std::bit_cast<float>(1U);
    x[1] = std::numeric_limits<float>::infinity();
    x[2] = std::numeric_limits<float>::quiet_NaN();
    CHECK(w2_activity(x) == 0x80000006U);
    CHECK(w2_block_reads(0, 6).saved() == 102);
    CHECK(w2_block_reads(1, 6).saved() == 93);
    CHECK(w2_block_reads(UINT32_MAX, 6).saved() == 0);

    // One lane owns two output rows. Keep accumulators across MX blocks.
    std::array<float, 64> dense{}, sparse{};
    for (auto mask : {0U, 0x80000001U, 0xaaaaaaaaU, UINT32_MAX, 0x01010101U, 0U}) {
        for (unsigned i = 0; i < 32; ++i)
            x[i] = mask & (1U << i) ? float(int(i) - 13) / 7.0f + 0.01f : -0.0f;
        CHECK(w2_activity(x) == mask);
        unsigned reads = mask ? 64U : 0U;
        for (unsigned lane = 0; lane < 32; ++lane) {
            auto accumulate = [&](auto& out, unsigned i) {
                for (unsigned r = lane * 2; r < lane * 2 + 2; ++r) {
                    const float weight = (i + r) % 3 ? -1.5f : 2.0f;
                    out[r] += weight * x[i];
                }
            };
            for (unsigned i = 0; i < 32; ++i) accumulate(dense, i);
            visit_w2_columns(w2_activity(x), [&](unsigned i) {
                ++reads;
                accumulate(sparse, i);
            });
        }
        CHECK(reads == w2_block_reads(mask, 64).skipped_path);
        for (unsigned r = 0; r < 64; ++r)
            CHECK(std::bit_cast<unsigned>(dense[r]) == std::bit_cast<unsigned>(sparse[r]));
    }
}
} // namespace

int main() {
    dispatch();
    wave32();
}
