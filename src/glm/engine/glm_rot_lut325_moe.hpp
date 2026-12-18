#pragma once
// GLM engine: the MoE seam of a layer whose routed experts are a rot-lut325 bank (the routed replacement of
// strix/weight/hybrid_rot_lut_overlay.hpp, glm/load/glm_hybrid_rot_lut.hpp). Every other layer goes to the wrapped
// seam unchanged.
#include "strix/glm/engine.hpp"

#include <memory>

namespace strix::glm::engine {

// Wraps `incumbent`. forward() of a layer with MoeLayerWeights::r325 runs, for any R >= 1 rows:
//   routed   stage_a8(x) once per wide tile (up to 512 rows); for R == 1 direct Chunk=1 decode walks; for R >= 2
//            expert-major GPU compact_route_plan + grouped integer walks with R15 activation (Chunk=4 for small verify
//            windows, bit-exact v_wmma_i32_16x16x16_iu8 kWmmaChunk=32 tiled prefill for R >= 16); stage_a8 of the
//            activations; grouped down walk (strix/hip_rot_lut325_launcher.hpp, core::rot_lut325::kIntegerIdentity)
//   shared   the layer's shared expert on its EXL3 image once per tile through the engine's LinearRunner and dev::swiglu
//   combine  R16 slot-ordered FMA fold over the row's eight experts (+ shared), via dev::moe_combine (R == 1) or
//            combine_pairs with inverse (R >= 2)
// Every row's bits depend on that row only (bit-identical across R == 1 decode, verify and wide-tile prefill).
// A replaced layer does not publish (publishes(w) / publishes_split(w) are false for it): the engine's exchange carries
// its partial. Every other layer delegates both queries and forward() to the wrapped seam, so intact EXL3 layers keep
// direct publication and the split-producer overlap.
std::shared_ptr<MoePath> rot_lut325_moe(std::shared_ptr<MoePath> incumbent);

}  // namespace strix::glm::engine
