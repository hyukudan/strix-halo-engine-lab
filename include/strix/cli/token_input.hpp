#pragma once

#include <cstdint>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::cli {

// Pair commands accept @file, trim surrounding whitespace and ignore empty
// fields. Keep conversion in the caller so legacy diagnostics survive.
template<class Integer>
[[nodiscard]] auto comma_ids(const std::string& text, Integer parse) {
    std::vector<decltype(parse(text))> ids;
    constexpr auto space = " \t\r\n";
    for (std::size_t begin = 0; begin < text.size();) {
        const auto end = text.find(',', begin);
        const auto field = text.substr(begin, end - begin);
        const auto first = field.find_first_not_of(space);
        if (first != std::string::npos)
            ids.push_back(parse(field.substr(first, field.find_last_not_of(space) - first + 1U)));
        if (end == std::string::npos) break;
        begin = end + 1U;
    }
    return ids;
}

template<class Integer>
[[nodiscard]] auto pair_ids(std::string argument, Integer parse) {
    if (!argument.empty() && argument.front() == '@') {
        std::ifstream in(argument.substr(1));
        if (!in) throw std::invalid_argument("cannot read " + argument.substr(1));
        argument.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    return comma_ids(argument, parse);
}

// Compatibility with commands that extract decimal runs from annotated
// prompt dumps. Strict comma-separated arguments use their own grammar.
[[nodiscard]] inline std::vector<std::uint32_t> digit_run_ids(const std::string& text) {
    std::vector<std::uint32_t> ids;
    constexpr auto digits = "0123456789";
    for (auto start = text.find_first_of(digits); start != std::string::npos;) {
        const auto end = text.find_first_not_of(digits, start);
        ids.push_back(static_cast<std::uint32_t>(std::stoul(text.substr(start, end - start))));
        start = text.find_first_of(digits, end);
    }
    return ids;
}

[[nodiscard]] inline std::vector<std::uint32_t> read_digit_run_ids(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    return digit_run_ids({std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()});
}

} // namespace strix::cli
