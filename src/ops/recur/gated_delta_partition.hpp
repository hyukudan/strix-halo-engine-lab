#pragma once

// Included by the native GDN owner after the rows and gate policies.
// A value head v reads Q and K head v % key_heads. Partition every band in
// the same order. State retains its global strides, so no weight repacking
// or checkpoint format change is involved. The mapping is the shared
// dist::lockstep::gdn_value_head (strix/dist/lockstep_head_tp.hpp).
struct GdnLocalGate : ops::recur::ScalarGate {
    unsigned rank;
    __device__ unsigned local_head(unsigned head, unsigned keys) const {
        return dist::lockstep::gdn_value_head(head, keys, rank);
    }
};
template<unsigned Rank>
struct GdnLocalRows : GdnRowSpanBinder {
    __device__ static unsigned local_head(unsigned head, unsigned keys) {
        return dist::lockstep::gdn_value_head(head, keys, Rank);
    }
};

template <class Site>
void launch_gdn_head_slice(const Site& in, unsigned key_width, dist::lockstep::Execution& pair) {
    const auto half = key_width / 2U;
    if (!half || key_width % 2U || in.segments.count < 2U || in.segments.first[1] != 4U * key_width ||
        in.segments.first[2] != 6U * key_width || (in.segments.count != 2U && in.segments.count != 4U))
        throw std::invalid_argument("head partition requires Q8 Q/K and two value bands");
    const auto offset = pair.routed.rank * half;
    Site qkv{}, z{};
    using dist::lockstep::append_q8_range;
    for (unsigned i = 0; i < 4U; ++i) append_q8_range(qkv, in, 0U, i * key_width + offset, half);
    for (unsigned i = 0; i < 2U; ++i) append_q8_range(z, in, 1U, i * key_width + offset, half);
    for (unsigned m = 2; m < in.segments.count; ++m)
        append_q8_range(z, in, m, 0U, in.segments.first[m + 1U] - in.segments.first[m]);
    q8_rows::launch(qkv, false, pair.stream);
    q8_rows::launch(z, false, pair.stream);
}
