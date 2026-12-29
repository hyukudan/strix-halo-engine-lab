#pragma once

#include <cstdint>
#include <stdexcept>

namespace strix::qwen35 {

inline constexpr int no_capture = -1;

[[nodiscard]] constexpr bool capture_enabled(int index, std::uint32_t layers) {
    if (index == no_capture) return false;
    if (index < 0 || static_cast<std::uint32_t>(index) >= layers)
        throw std::invalid_argument("capture_layer_index outside decoder");
    return true;
}

// Both buffers are optional. The graph window must keep a stable address
// even while prefill collects consecutive windows into the prompt buffer.
struct CaptureBuffers {
    float* window = nullptr;
    float* prompt = nullptr;
};

template<class AllocateRows>
[[nodiscard]] CaptureBuffers allocate_capture(int index, std::uint32_t layers, std::uint32_t window_rows,
                                              std::uint32_t prompt_rows, AllocateRows allocate) {
    if (!capture_enabled(index, layers)) return {};
    return {allocate(window_rows), allocate(prompt_rows)};
}

}  // namespace strix::qwen35
