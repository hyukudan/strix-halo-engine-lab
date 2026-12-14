#pragma once

#include "strix/core/parse_number.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::serve {

// Stop token ids of a generation: one sorted set without duplicates, shared by the command lines and the servers.

// The markers that end a turn of a ChatML-template model (strix/serve/chat_template.hpp): the turn end and the
// end of text. A pack's tokenizer EOS names only one of them (for the Qwen 3.5 / 3.8 packs <|endoftext|>, while a
// chat turn ends with <|im_end|>), so an entry point that stops on the tokenizer EOS alone runs past the other.
inline constexpr std::array<std::string_view, 2> kChatmlTurnEndMarkers{"<|im_end|>", "<|endoftext|>"};

// Token-ID generation needs only the GGUF EOS scalar and optional marker spellings. Validate against the
// engine's embedding rows even when the file has no encoder or uses an unsupported pre-tokenizer.
[[nodiscard]] std::vector<std::uint32_t> gguf_chatml_stop_tokens(const std::string& path, std::uint32_t vocab);

// A token id read from an integer metadata scalar of `bytes` bytes (`raw`: its little-endian bytes, zero-extended).
// A negative signed value is "no token" (UINT32_MAX, the tokenizer's absent id). A value no 32-bit id can hold
// throws std::out_of_range: an id is validated at its stored width and never narrowed first, so an oversized id
// cannot wrap onto a real token.
[[nodiscard]] constexpr std::uint32_t metadata_token_id(std::uint64_t raw, unsigned bytes, bool is_signed) {
    if (bytes == 0U || bytes > 8U) throw std::out_of_range("token id metadata width");
    if (is_signed && ((raw >> (bytes * 8U - 1U)) & 1U) != 0U) return UINT32_MAX;
    if (raw > UINT32_MAX) throw std::out_of_range("token id metadata exceeds 32 bits");
    return static_cast<std::uint32_t>(raw);
}

inline void add_stop_token(std::vector<std::uint32_t>& stops, std::uint32_t id) {
    const auto at = std::lower_bound(stops.begin(), stops.end(), id);
    if (at == stops.end() || *at != id) stops.insert(at, id);
}

// The tokenizer's EOS and every ChatML turn-end marker its vocabulary holds as one token, plus `extra`.
// `Tokenizer`: BpeTokenizer or a view with eos_token(), find(text) and vocab_size().
template <class Tokenizer>
[[nodiscard]] std::vector<std::uint32_t> chatml_stop_tokens(const Tokenizer& tokenizer,
                                                           std::span<const std::uint32_t> extra = {}) {
    std::vector<std::uint32_t> stops;
    const auto vocab = tokenizer.vocab_size();
    const auto add = [&](std::uint32_t id) {
        if (id < vocab) add_stop_token(stops, id);
    };
    add(tokenizer.eos_token());
    for (const auto marker : kChatmlTurnEndMarkers) add(tokenizer.find(marker));
    for (const auto id : extra) {
        if (id >= vocab) throw std::invalid_argument("stop token ID outside vocabulary");
        add_stop_token(stops, id);
    }
    return stops;
}

// A command-line stop list: one id or a comma-separated list ("248044,248046"), appended to `stops`. The option may
// repeat; every spelling ends in the same sorted set. Throws std::invalid_argument naming `option` on a malformed list.
inline void read_stop_token_list(std::string_view text, std::string_view option, std::vector<std::uint32_t>& stops) {
    const auto refuse = [&] { throw std::invalid_argument(std::string(option) + " expects ID or ID,ID,..."); };
    if (text.empty()) refuse();
    for (std::size_t begin = 0;;) {
        const auto comma = text.find(',', begin);
        const auto item = text.substr(begin, comma == std::string_view::npos ? comma : comma - begin);
        const auto id = core::parse_number<std::uint32_t>(item);
        if (!id) refuse();
        add_stop_token(stops, *id);
        if (comma == std::string_view::npos) return;
        begin = comma + 1U;
    }
}

// Explicit IDs replace tokenizer stops in either option order. Token-ID
// commands defer all tokenizer I/O until this choice is final.
class StopTokenCli {
public:
    template<class Next>
    bool read(std::string_view flag, Next&& next) {
        if (flag == "--stop-on-eos") tokenizer_ = true;
        else if (flag == "--stop-token") read_stop_token_list(next(), flag, ids_);
        else return false;
        return true;
    }

    template<class Discover>
    [[nodiscard]] std::vector<std::uint32_t> resolve(Discover&& discover) const {
        return tokenizer_ && ids_.empty() ? discover() : ids_;
    }

private:
    bool tokenizer_ = false;
    std::vector<std::uint32_t> ids_;
};

[[nodiscard]] inline bool is_stop_token(std::span<const std::uint32_t> sorted_stops, std::uint32_t id) noexcept {
    return std::binary_search(sorted_stops.begin(), sorted_stops.end(), id);
}

}  // namespace strix::serve
