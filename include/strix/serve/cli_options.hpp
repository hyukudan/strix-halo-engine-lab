#pragma once

#include "strix/option_value.hpp"
#include "strix/serve/http_server.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::serve {

// Common packed-server switches. Backend limits, MTP assets and topology
// are resolved only after the complete argument list has been read.
struct PackedServeOptions {
    std::string model;
    HttpServerConfig http;
    std::uint32_t slots = 8;
    bool explicit_slots = false, draft = true, mixed = true, trace = false;

    [[nodiscard]] static std::uint32_t number(std::string_view text, std::string_view flag) {
        const auto n = core::parse_number<std::uint32_t>(text);
        if (!n) throw std::invalid_argument(std::string(flag) + " expects an unsigned integer");
        return *n;
    }

    template<class Next>
    bool read(std::string_view flag, Next&& next, std::uint32_t& context) {
        if (flag == "--model") model = next();
        else if (flag == "--slots") {
            slots = number(next(), flag);
            explicit_slots = true;
        } else if (flag == "--context") context = number(next(), flag);
        else if (flag == "--bind") http.bind_address = next();
        else if (flag == "--port") {
            const auto port = number(next(), flag);
            if (port > 65535U) throw std::invalid_argument("--port exceeds 65535");
            http.port = static_cast<std::uint16_t>(port);
        } else if (flag == "--no-draft") draft = false;
        else if (flag == "--separate-prefill") mixed = false;
        else if (flag == "--trace-steps") trace = true;
        else return false;
        return true;
    }
};

// The two existing pair parsers differ in their accepted port width and
// diagnostic. Keep those checks local to the parser that reads the port.
template<class Options, class Next, class Number>
bool read_pair_capacity(Options& out, std::string_view flag, Next&& next, Number number) {
    if (flag == "--pair-cut") {
        out.pair_cut = number(next());
        if (!out.pair_cut) throw std::invalid_argument("--pair-cut must be positive");
    } else if (flag == "--prefix-cache-mb") out.prefix_cache_mb = number(next());
    else if (flag == "--sessions") out.sessions = true;
    else return false;
    return true;
}

inline void read_prompt_path(std::string& path, std::string_view value) {
    if (value.empty()) throw std::invalid_argument("--prompt-u32 needs a path");
    path = value;
}

// Service arguments shared after preset expansion. Each family supplies
// its effective slot limit and the numeric diagnostics of its command line.
template<class Options, class Next, class Number>
bool read_service_option(Options& out, std::string_view flag, Next&& next, Number number,
                         std::uint32_t max_slots) {
    if (flag == "--prompt-u32") read_prompt_path(out.prompt_u32, next());
    else if (flag == "--model-id") {
        out.model_id = next();
        if (out.model_id.empty()) throw std::invalid_argument("--model-id must not be empty");
        if constexpr (requires { out.model_id_given; }) out.model_id_given = true;
    } else if (flag == "--max-tokens") {
        out.max_tokens = number(next());
        if (!out.max_tokens) throw std::invalid_argument("--max-tokens must be positive");
        out.max_tokens_given = true;
    } else if (flag == "--slots") {
        out.slots = number(next());
        if (!out.slots || out.slots > max_slots)
            throw std::invalid_argument("--slots must be 1.." + std::to_string(max_slots));
        out.slots_given = true;
    } else if (flag == "--print-effective-config") out.print_effective_config = true;
    else if (flag == "--help" || flag == "-h") out.help = true;
    else return false;
    return true;
}

} // namespace strix::serve
