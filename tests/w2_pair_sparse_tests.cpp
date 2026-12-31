#include <strix/hip/core/moe_w2_pair_sparse.cuh>
#include "w2_pair_sparse_fixture.hpp"

int main() {
    check_pair_parity([]<unsigned M>(const float* x, unsigned mid) {
        return w2_pair_mask<M>(x, mid);
    });
    float a[128] = {};
    for (unsigned i = 0; i < 12; ++i) a[i] = 1.f;
    check(w2_pair_mask<4>(a,32) == 4095);
    a[127] = std::numeric_limits<float>::denorm_min();
    check(w2_pair_mask<4>(a,32) == 65535);
    check(w2_pair_mask<4>(a,32,13) == 36863);
    check(w2_pair_mask<1>(a,32,0) == 4095);
    std::uint8_t bad[17] = {255};
    try {
        (void)pack_w2_pairs(bad,1,32);
        return 1;
    } catch (const std::invalid_argument&) {}
    std::puts("W2 pair dense parity passed");
}
