#pragma once

// Plans and launch arguments of rot-lut275 on the shared pair schedules (strix/core/rot_lut325_launch.hpp): the same
// structs over this format's Shape. Routes, the staged-input launch, pair lists, the ordered combine and the default
// gated activation do not depend on the format and are the rot_lut325 ones.
#include "strix/core/rot_lut275.hpp"
#include "strix/core/rot_lut325_launch.hpp"

namespace strix::core::rot_lut275 {

using rot_lut325::CombineLaunch, rot_lut325::PairList, rot_lut325::Plan, rot_lut325::Routes, rot_lut325::StageA8Launch;
using rot_lut325::kBurstTiles, rot_lut325::kWalkWaves, rot_lut325::kWmmaChunk, rot_lut325::select_walk_burst, rot_lut325::swiglu;

[[nodiscard]] constexpr Plan plan(Shape s, unsigned inputs, unsigned top_k = 0, bool slot_inputs = false,
                                  bool combine = false) noexcept {
    return rot_lut325::plan_for(s, inputs, top_k, slot_inputs, combine);
}
[[nodiscard]] constexpr Plan plan(Shape shape, unsigned inputs, Routes routes) noexcept {
    return rot_lut325::plan_for(shape, inputs, routes);
}
using Launch = rot_lut325::BasicLaunch<Shape>;
using WalkA8Launch = rot_lut325::BasicWalkA8Launch<Shape>;

// CPU counterpart for the gather and ordered combine with host spans.
void moe(View matrix, std::span<const float> x, unsigned inputs, Routes routes, std::span<float> output);

}  // namespace strix::core::rot_lut275
