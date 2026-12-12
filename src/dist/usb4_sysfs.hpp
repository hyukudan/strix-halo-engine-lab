#pragma once

#include <algorithm>
#include <fstream>
#include <string>

namespace strix::dist::usb4 {

inline std::string read_text(const std::string& path) {
    std::ifstream in(path);
    std::string text;
    std::getline(in, text);
    while (!text.empty() && (text.back() == '\n' || text.back() == ' ' || text.back() == '\r')) text.pop_back();
    return text;
}

inline double leading_number(const std::string& text) {
    try { return text.empty() ? 0.0 : std::stod(text); } catch (...) { return 0.0; }
}

// XDomain speeds are per lane. Both directions must carry the exchange.
inline double link_gbps(const std::string& sysfs, const std::string& xdomain) {
    const auto x = sysfs + "/" + xdomain + "/";
    const double rx = leading_number(read_text(x + "rx_speed")) * std::max(1.0, leading_number(read_text(x + "rx_lanes")));
    const double tx = leading_number(read_text(x + "tx_speed")) * std::max(1.0, leading_number(read_text(x + "tx_lanes")));
    return std::min(rx, tx);
}

} // namespace strix::dist::usb4
