#include "strix/ds41_prefill_tuning.hpp"
#include <cstdio>
#include <initializer_list>

using namespace strix::ds41::prefill_tuning;
static_assert(attention_rows(16383, 1024, 64) == 8);
static_assert(attention_rows(65535, 1024, 64) == 128);
static_assert(attention_rows(16384, 1024, 64) == 128);
static_assert(attention_rows(65536, 1024, 64) == 256);
static_assert(attention_rows(65536, 192, 64) == 64);
static_assert(attention_rows(65536, 24, 64) == 8);
static_assert(attention_rows(65536, 1024, 64, 1048576) == 32);
static_assert(attention_rows(65536, 1024, 64, 1048576, 16) == 8);
static_assert(dense_outputs(5120, 1792, 1024) == 16);
static_assert(dense_outputs(1280, 32768, 1024) == 32);
static_assert(moe_rows(5120, 1280, 4096, 6, 384) == 16);
static_assert(moe_rows(1024, 512, 4096, 6, 128) == 32);
static_assert(down_stage(1280, 5120));
static_assert(!down_stage(2304, 5120));
static_assert(!window_owners(4096, 8, true).cut && !window_owners(4096, 128, false).cut);
static_assert(!window_owners(4095, 128, true).cut && !window_owners(384, 128, true).cut);
int main() {
    for (unsigned width : {64U, 128U, 256U}) {
        const auto map = window_owners(4096, width, true);
        unsigned local[2]{};
        for (unsigned row = 0; row < 4096; ++row) {
            const unsigned rank = map.owner(row / width);
            if (rank != row / 2048 || map.before(rank, row / width) * width + row % width != local[rank]++) return 2;
            for (unsigned key = row > 127 ? row - 127 : 0; key <= row; ++key)
                if (map.owner(key / width) != rank && key % 2048 < 2048 - 128) return 3;
        }
    }
    for (unsigned chunk = 1; chunk <= 2048; ++chunk) {
        const unsigned rows = attention_rows(32768, chunk, 64);
        if (!rows || rows > 256 || chunk % rows) return 1;
    }
    std::puts("prefill resource selector checks pass");
}
