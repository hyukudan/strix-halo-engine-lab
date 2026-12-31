#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::magi2 {

// The embedding precedes the decoder outputs, so counting from the end
// gives the same offset in the zero-based block array.
inline constexpr int qwen_capture_layer_index = 64 - 3;

struct QwenPrompt {
    std::vector<std::uint32_t> ids;
    std::size_t prompt_start;  // keep captured rows [prompt_start, ids.size()), including chat close
};

// MAGI-2 text-only conditioning contract. render_user applies the Qwen chat
// template to one user message without a generation prompt. encode adds no specials.
template<class RenderUser, class Encode>
QwenPrompt format_qwen_prompt(std::string_view prompt, RenderUser render_user, Encode encode, std::uint32_t im_end) {
    constexpr std::string_view rules =
        "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
        "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
        "请结合参考素材理解后面的 User Prompt。\n\n";
    constexpr std::string_view label = "User Prompt:";
    const auto body = encode(prompt);
    if (body.size() > 16384) throw std::invalid_argument("MAGI-2 prompt exceeds 16384 tokens");
    const auto chat = render_user(std::string(rules).append(label).append("\n").append(prompt));
    const auto marker = encode(label);
    const auto start = std::search(chat.begin(), chat.end(), marker.begin(), marker.end());
    if (marker.empty() || start == chat.end()) throw std::invalid_argument("missing MAGI-2 prompt label");
    const auto separator = start + static_cast<std::ptrdiff_t>(marker.size());
    const auto close = std::find(chat.rbegin(), chat.rend(), im_end);
    if (close == chat.rend() || close.base() <= separator) throw std::invalid_argument("missing Qwen chat close");

    // Undo template trimming and prevent a BPE merge across the delimiter.
    const auto newline = encode("\n");
    QwenPrompt result{{chat.begin(), separator}, 0};
    result.ids.insert(result.ids.end(), newline.begin(), newline.end());
    result.prompt_start = result.ids.size();
    result.ids.insert(result.ids.end(), body.begin(), body.end());
    result.ids.insert(result.ids.end(), close.base() - 1, chat.end());
    return result;
}

}  // namespace strix::magi2
