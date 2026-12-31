#include "h3/dist/pair_options.hpp"
#include "h3/dist/schedule.hpp"
#include "strix/dist/communicator.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strix::h3::dist;

static_assert(stage_full_kv(true, false));
static_assert(!stage_full_kv(false, false));
static_assert(!stage_full_kv(false, true));

int main() {
    constexpr std::size_t stats_bytes = 2U * kInner * sizeof(float);
    static_assert(stats_bytes == 57344U);
    const auto split = Split::of(128);
    int failures = 0;
    for (const auto fmt : {KvFmt::bf16, KvFmt::i8, KvFmt::i4}) {
        const auto bytes = kv_wire_bytes(split.message_bytes(), fmt);
        std::vector<unsigned char> slab(bytes + sizeof(strix::dist::Trailer)), tx(bytes);
        auto* producer = stage_full_kv(true, true) ? slab.data() : tx.data();
        // Pattern every BF16 K row and V column, or the packed codes and scales.
        for (std::size_t i = 0; i < bytes; ++i)
            producer[i] = static_cast<unsigned char>(i * 37U + i / kInner);
        const std::vector<unsigned char> expected(producer, producer + bytes);

        // Ordinary host stats staging writes both regions before K/V starts.
        std::memset(slab.data(), 0x55, stats_bytes);
        std::memset(slab.data() + stats_bytes, 0xaa, sizeof(strix::dist::Trailer));
        if (!std::equal(expected.begin(), expected.end(), producer)) {
            std::fprintf(stderr, "stats corrupted K/V before CRC (format %u)\n", static_cast<unsigned>(fmt));
            ++failures;
        }
    }
    return failures;
}
