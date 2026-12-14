#pragma once

#include "strix/serve/engine.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <utility>

namespace strix::serve {

// Family parsers own token framing and tool delimiters. The queue delivers
// pieces and the HTTP drain finishes the same parser. A retained callback
// must neither keep the presentation alive nor access it after destruction.
template<class Parser, class... Args>
[[nodiscard]] std::shared_ptr<GenerationOutput> make_token_output(Args&&... args) {
    auto output = std::make_shared<GenerationOutput>();
    output->tool_frames_parsed = true;
    auto parser = std::make_shared<Parser>(std::forward<Args>(args)...);
    const std::weak_ptr<GenerationOutput> weak = output;
    output->consume_tokens = [parser, weak](std::span<const std::uint32_t> ids) {
        if (const auto presentation = weak.lock()) parser->push(ids, *presentation);
        return true;
    };
    output->finish_tokens = [parser, weak] {
        if (const auto presentation = weak.lock()) parser->finish(*presentation);
    };
    return output;
}

} // namespace strix::serve
