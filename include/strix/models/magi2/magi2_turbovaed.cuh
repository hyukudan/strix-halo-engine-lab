#pragma once
#include "cuda/core/video_volume.cuh"
#include "strix/models/magi2/magi2_turbovaed.hpp"
namespace strix::magi2 {
using TurboVAEDCuda = turbo_detail::Decoder<exec::volume::Cuda>;
}
