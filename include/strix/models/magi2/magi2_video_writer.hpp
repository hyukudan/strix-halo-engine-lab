#pragma once
#include "strix/exec/video_writer.hpp"

namespace strix::magi2 {
// TurboVAED emits packed RGB8 with 16x spatial expansion.
// VideoWriter out(16*w, 16*h, directory);
// decoder.decode(z, t, h, w, std::ref(out));
// out.finish();
using VideoWriter = exec::VideoWriter;
}
