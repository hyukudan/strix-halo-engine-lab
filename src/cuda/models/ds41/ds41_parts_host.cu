// deepseek41 CUDA parts-host kernels: resident-expert routes and the seeded combine (cuda_ds41_parts_host.hpp).

#include "../../core/moe_export_window.cuh"
#include "../../core/moe_resident_routes.cuh"
#include "../../core/moe_seeded_combine.cuh"
#include "strix/cuda/ds41_parts_host.hpp"

#include <cuda_runtime.h>

#include <stdexcept>

namespace strix::ds41::cuda {

void enqueue_export_window(const ExportWindowView& v, cudaStream_t stream) {
    if (v.rows == 0U || v.top_k == 0U || v.hidden % 32U || !v.flag) throw std::invalid_argument("ds41 cuda export window: inconsistent arguments");
    STRIX_CUDA_CHECK(::strix::cuda::core::launch_export_window(v, stream));
}

void enqueue_resident_routes(const ResidentRoutesView& v, cudaStream_t stream) {
    if (v.rows == 0U || v.top_k == 0U || v.top_k > 16U || v.experts == 0U || v.experts > 1024U || !v.ids || !v.slot_of)
        throw std::invalid_argument("ds41 cuda resident routes: inconsistent arguments");
    STRIX_CUDA_CHECK(::strix::cuda::core::launch_resident_routes(v, false, stream));
}
void enqueue_resident_routes_block(const ResidentRoutesView& v, cudaStream_t stream) {
    if (v.rows == 0U || v.top_k == 0U || v.top_k > 16U || v.experts == 0U || v.experts > 1024U || !v.ids || !v.slot_of)
        throw std::invalid_argument("ds41 cuda resident routes: inconsistent arguments");
    STRIX_CUDA_CHECK(::strix::cuda::core::launch_resident_routes(v, true, stream));
}

void enqueue_seeded_combine(const SeededCombineView& c, cudaStream_t stream) {
    const std::uint64_t n = std::uint64_t{c.rows} * c.hidden;
    if (!n) return;
    if (c.top_k == 0U || c.top_k > 16U || !c.tables) throw std::invalid_argument("ds41 cuda seeded combine: inconsistent arguments");
    STRIX_CUDA_CHECK(::strix::cuda::core::launch_seeded_combine(c, n, stream));
}

}  // namespace strix::ds41::cuda
