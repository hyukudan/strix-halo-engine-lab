#include "strix/models/magi2/magi2_qwen_prompt.hpp"
#include "strix/qwen35/layer_capture.hpp"

#include <cassert>

int main() {
    using namespace strix;
    constexpr int layer = magi2::qwen_capture_layer_index;
    static_assert(layer == 61 && layer + 1 == (64 + 1) - 3);
    static_assert(qwen35::capture_enabled(layer, 64));
    static_assert(!qwen35::capture_enabled(qwen35::no_capture, 64));
    unsigned allocations = 0;
    float buffers[2]{};
    const auto allocate = [&](std::uint32_t rows) {
        assert(rows == (allocations == 0 ? 32U : 4096U));
        return &buffers[allocations++];
    };
    const auto off = qwen35::allocate_capture(qwen35::no_capture, 64, 32, 4096, allocate);
    assert(!off.window && !off.prompt && allocations == 0);
    const auto on = qwen35::allocate_capture(layer, 64, 32, 4096, allocate);
    assert(on.window == buffers && on.prompt == buffers + 1 && allocations == 2);
    for (int invalid : {-2, 64}) {
        try {
            (void)qwen35::capture_enabled(invalid, 64);
            assert(false);
        } catch (const std::invalid_argument&) {}
    }

    using Ids = std::vector<std::uint32_t>;
    const auto render = [](const std::string& message) {
        assert(message.ends_with("\n\nUser Prompt:\n  rain \n"));
        return Ids{1, 2, 3, 99, 4, 5};  // merged delimiter, trimmed prompt
    };
    const auto encode = [](std::string_view text) {
        if (text == "User Prompt:") return Ids{2, 3};
        if (text == "\n") return Ids{5};
        assert(text == "  rain \n");
        return Ids{6, 7, 8};
    };
    const auto prompt = magi2::format_qwen_prompt("  rain \n", render, encode, 4);
    assert(prompt.prompt_start == 4);
    assert(prompt.ids == Ids({1, 2, 3, 5, 6, 7, 8, 4, 5}));
}
