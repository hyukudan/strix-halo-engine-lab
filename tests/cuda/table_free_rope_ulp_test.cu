#include "strix/cuda/ds41_attention.hpp"

#include <cstdio>
#include <cstring>

namespace a = strix::ds41::attn;
namespace ca = strix::ds41::cuda::attn;

__global__ void phases(const strix::attn::RopeFreqs32* f, unsigned start, a::RopeRow* out) {
    const unsigned row = blockIdx.x, i = threadIdx.x;
    strix::attn::RopePhase{f, start + row}.pair(i, out[row].c[i], out[row].s[i]);
}

int main() {
    (void)strix::ds41::cuda::select_device(0);
    constexpr unsigned batch = 8192, positions = 1U << 20;
    ca::RopeFrequencies freqs;
    strix::ds41::cuda::DeviceBuffer<a::RopeRow> rows(batch);
    for (auto kind : {a::RopeKind::window, a::RopeKind::compressed}) {
        for (unsigned p = 0; p < positions; p += batch) {
            phases<<<batch, 32>>>(freqs.table(kind), p, rows.get());
            const auto actual = rows.download();
            for (unsigned i = 0; i < batch; ++i) {
                const auto ref = a::rope_row(kind, p + i);
                if (std::memcmp(&actual[i], &ref, sizeof(ref))) {
                    std::fprintf(stderr, "RoPE mismatch kind %u position %u\n", unsigned(kind), p + i);
                    return 1;
                }
            }
        }
    }
}
