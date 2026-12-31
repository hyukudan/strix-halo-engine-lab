#include <strix/cuda/core/moe_w2_pair_sparse.cuh>
#include "w2_pair_sparse_fixture.hpp"

int main() {
    // Emulate the 32 lane votes, including rows with different live pairs.
    check_pair_parity([]<unsigned M>(const float* x, unsigned mid) {
        unsigned votes = 0;
        for (unsigned lane = 0; lane < 32; ++lane)
            for (unsigned m = 0; m < M; ++m)
                if (x[m * mid + lane] != 0.f) votes |= 1U << lane;
        return strix::moe::cuda::pair_mask<M>(votes);
    });

    using strix::moe::cuda::pair_mask;
    for (unsigned mask = 0; mask <= 0xffffU; ++mask) {
        const unsigned votes = (mask << 16) | mask;
        check(pair_mask<1>(votes, 0) == mask);
        check(pair_mask<4>(votes) == (std::popcount(mask) > 12 ? 0xffffU : mask));
        check(pair_mask<8>(mask << 16, 16) == mask);
    }
    std::puts("CUDA W2 pair ballot and dense parity passed");
}
