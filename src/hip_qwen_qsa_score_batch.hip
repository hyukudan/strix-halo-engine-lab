#include "hip_qsa_score_launch.hpp"

#include "strix/hip_wave32_dpp.hpp"
#include "strix/qsa_shape.hpp"

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace strix {
namespace {

#include "hip_qsa_score_views.inc"
#define STRIX_QSA_SCORER_ONLY
#include "hip_qsa_prefill_flash.inc"
#undef STRIX_QSA_SCORER_ONLY

namespace qsa_flash {
#include "hip_qsa_score_batch_dispatch.inc"
}

} // namespace

void qsa_score_launch::batch(const void* device_descriptors, const void* keys, bool packed, const uint2* ranges,
    unsigned index_dim, unsigned max_blocks, unsigned cta_rows, bool split_loads, unsigned count, hipStream_t stream) {
    using Group = qsa_flash::ScoreGroup<64U>;
    static_assert(std::is_trivially_copyable_v<Group>);
    qsa_flash::launch_score_batch(static_cast<const Group*>(device_descriptors), keys, packed, ranges,
        index_dim, max_blocks, cta_rows, split_loads, count, stream);
}

} // namespace strix
