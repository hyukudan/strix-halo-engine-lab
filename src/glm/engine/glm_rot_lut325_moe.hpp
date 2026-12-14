#pragma once
// GLM engine: the MoE seam of a layer whose routed experts are a rot-lut325 bank (the routed replacement of
// strix/weight/hybrid_rot_lut_overlay.hpp, glm/load/glm_hybrid_rot_lut.hpp). Every other layer goes to the wrapped
// seam unchanged.
#include "strix/glm/engine.hpp"

#include <memory>

namespace strix::glm::engine {

// Wraps `incumbent`. forward() of a layer with MoeLayerWeights::r325 runs, for 1..8 rows:
//   routed   stage_a8(x) once for the row's eight experts; gate and up of every (row, expert) pair in one integer walk
//            with the R15 activation; stage_a8 of the activations; the down walk per pair
//            (strix/hip_rot_lut325_launcher.hpp, core::rot_lut325::kIntegerIdentity)
//   shared   the layer's shared expert on its EXL3 image through the engine's LinearRunner and dev::swiglu
//   combine  dev::moe_combine (R16: the row's eight experts in ascending id by FMA, then + shared)
// Every row's bits depend on that row only. A replaced layer does not publish (publishes(w) / publishes_split(w) are
// false for it): the engine's exchange carries its partial. Every other layer delegates both queries and forward() to
// the wrapped seam, so intact EXL3 layers keep direct publication and the split-producer overlap.
std::shared_ptr<MoePath> rot_lut325_moe(std::shared_ptr<MoePath> incumbent);

}  // namespace strix::glm::engine
