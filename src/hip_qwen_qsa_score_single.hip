#include "hip_qsa_score_launch.hpp"

#include "strix/hip_wave32_dpp.hpp"
#include "strix/qsa_shape.hpp"

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cstring>
#include <stdexcept>

namespace strix {
namespace {

#include "hip_qsa_score_views.inc"
#define STRIX_QSA_SCORER_ONLY
#include "hip_qsa_prefill_flash.inc"
namespace qsa_flash {
#include "hip_qsa_score_dispatch.inc"
}
#undef STRIX_QSA_SCORER_ONLY

} // namespace

void qsa_score_launch::single(unsigned rows, unsigned cta_rows, bool split_loads, const void* views,
    const void* keys, bool packed, unsigned blocks, unsigned index_dim, float* maxima,
    unsigned maxima_stride, const uint2* ranges, hipStream_t stream) {
    const auto launch = [&]<unsigned Rows>() {
        QsaRowsScoreViews<Rows> scores{};
        static_assert(std::is_trivially_copyable_v<decltype(scores)>);
        std::memcpy(&scores, views, sizeof(scores));
        qsa_flash::launch_score_single(scores, cta_rows, split_loads, keys, packed,
            blocks, index_dim, maxima, maxima_stride, ranges, stream);
    };
    switch (rows) {
    case 16U: launch.template operator()<16U>(); break;
    case 32U: launch.template operator()<32U>(); break;
    case 64U: launch.template operator()<64U>(); break;
    default: throw std::logic_error("QSA scorer requires 16, 32 or 64 rows");
    }
}

} // namespace strix
