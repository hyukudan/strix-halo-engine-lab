#include <hip/hip_runtime.h>

#include "core/hip_rot_lut325_kernels.hpp"
#include "moe_core/compact_route_plan.hpp"
#include "strix/hip_rot_lut325_launcher.hpp"
#include "strix/moe/declared_exp.hpp"

namespace strix::hip_rot_lut325 {

hipError_t launch(const core::rot_lut325::Launch& args, hipStream_t stream) {
    return core::rot_lut325::device::launch<Wave32, Runtime>(args, stream);
}

namespace {
namespace device = core::rot_lut325::device;
// SiLU(gate) * up with the declared exponential: basic IEEE operations
// only, so the host statement gives the same bits.
struct Swiglu {
    __device__ static __forceinline__ float apply(float gate, float up) { return core::rot_lut325::swiglu(gate, up); }
};
// The clamped SwiGLU of a family that declares one (strix/moe/declared_exp.hpp), at the limit of the launch header.
struct SwigluClamped {
    __device__ static __forceinline__ float apply(float gate, float up) {
        return moe::declared_math::swiglu_clamped(gate, up, core::rot_lut325::kSwigluClampLimit);
    }
};
}  // namespace

hipError_t stage_a8(const core::rot_lut325::StageA8Launch& args, hipStream_t stream) {
    return device::launch_stage_a8<Wave32, Runtime>(args, stream);
}
hipError_t project_a8(const core::rot_lut325::WalkA8Launch& args, hipStream_t stream) {
    return device::launch_walk_a8<Wave32, Runtime, device::Plain>(args, stream);
}
hipError_t swiglu_a8(const core::rot_lut325::WalkA8Launch& args, hipStream_t stream) {
    return device::launch_walk_a8<Wave32, Runtime, device::Gated<Swiglu>>(args, stream);
}
hipError_t swiglu_clamped_a8(const core::rot_lut325::WalkA8Launch& args, float limit, hipStream_t stream) {
    if (!(limit == core::rot_lut325::kSwigluClampLimit)) return hipErrorInvalidValue;
    return device::launch_walk_a8<Wave32, Runtime, device::Gated<SwigluClamped>>(args, stream);
}
hipError_t combine_pairs(const core::rot_lut325::CombineLaunch& args, hipStream_t stream) {
    return device::launch_combine_pairs<Wave32, Runtime>(args, stream);
}
hipError_t scatter_pairs(const core::rot_lut325::ScatterPairsLaunch& args, hipStream_t stream) {
    return device::launch_scatter_pairs<Wave32, Runtime>(args, stream);
}
hipError_t tile_pairs(const core::rot_lut325::CompactPairsLaunch& args, const unsigned* active,
                      const unsigned* experts, const unsigned* begins, hipStream_t stream) {
    if (!args.valid() || !args.short_groups || args.inverse || !active || !experts || !begins) return hipErrorInvalidValue;
    namespace compact = moe_core::expert_batch_decode;
    const compact::CompactOutput out{args.count, args.experts, args.begins, args.rows, args.slots,
                                     nullptr, nullptr, nullptr, args.first, args.tile_rows, false, args.short_groups};
    compact::tile_compact<32U><<<1U, 32U, 0, stream>>>(active, experts, begins, out);
    return hipGetLastError();
}
hipError_t compact_pairs(const core::rot_lut325::CompactPairsLaunch& args, hipStream_t stream) {
    if (!args.valid()) return hipErrorInvalidValue;
    namespace compact = moe_core::expert_batch_decode;
    const compact::CompactRoutes routes{args.ids, nullptr, args.assignments, args.top_k, args.first, args.end};
    const compact::CompactOutput out{args.count, args.experts, args.begins, args.rows, args.slots,
                                     args.inverse, nullptr, nullptr, args.first, args.tile_rows, false, args.short_groups};
    const unsigned range = args.end - args.first;
    if (range <= 256U) return compact::enqueue_compact<256U, 256U>(routes, out, stream);
    if (range <= 384U) return compact::enqueue_compact<384U, 384U>(routes, out, stream);
    return compact::enqueue_compact<512U, 512U>(routes, out, stream);
}

}  // namespace strix::hip_rot_lut325
