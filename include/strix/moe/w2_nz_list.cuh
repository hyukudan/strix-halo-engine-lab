#pragma once

#include <strix/moe/w2_nz_list.hpp>

#if defined(__CUDACC__) || defined(__HIPCC__)
namespace strix::moe {

// Call from one thread per unique expert after all W1 ballots are visible.
// Order the W2 reader after completion of all list writers.
__device__ inline void build_nz_union_list(NzUnionArgs a, unsigned row) {
    detail::build_nz_row(a, row);
}

} // namespace strix::moe
#endif
