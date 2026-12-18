#pragma once

#include "strix/option_value.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>

namespace strix::cli {

// Dense single-request inputs. Generation spelling and all initial values
// belong to the route. Unsupported aliases are left to its normal rejection.
struct GenerationArgs {
    std::string& model;
    std::string& prompt_ids;
    std::uint32_t& generate;
    std::uint32_t& rows;
    std::uint32_t& max_positions;
    bool& inspect;
    std::string_view generate_flag;

    template<class Next>
    bool read(std::string_view flag, Next&& next) const {
        if (flag == "--model") model = next();
        else if (flag == "--prompt-ids") prompt_ids = next();
        else if (flag == generate_flag) generate = core::parse_u32(next());
        else if (flag == "--rows") rows = core::parse_u32(next());
        else if (flag == "--max-pos") max_positions = core::parse_u32(next());
        else if (flag == "--print-effective-config") inspect = true;
        else return false;
        return true;
    }
};

// Two-rank prefill commands use the same placement and transport options.
// The family supplies its default port and its existing integer grammar.
struct PairArgs {
    explicit PairArgs(std::uint32_t default_port) : port(default_port) {}

    std::string ids, placement = "auto", transport = "usb4auto", peer, self_cut;
    std::uint32_t repeat = 1, port;
    int legacy_rank = -1;

    template<class Next, class Integer>
    bool read_pair(std::string_view flag, Next&& next, Integer parse) {
        if (flag == "--prompt-ids") ids = next();
        else if (flag == "--repeat") repeat = std::max(1U, parse(next()));
        else if (flag == "--placement") placement = next();
        else if (flag == "--transport") transport = next();
        else if (flag == "--peer") peer = next();
        else if (flag == "--port") port = parse(next());
        else if (flag == "--rank") legacy_rank = static_cast<int>(parse(next()));
        else if (flag == "--self-cut") self_cut = next();
        else return false;
        return true;
    }
};

} // namespace strix::cli
