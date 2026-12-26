#pragma once

#include <string>
#include <string_view>

namespace strix::dist {

// ConfigFS is per endpoint. -1 inherits the module setting at open.
// This post-open snapshot cannot identify the mode latched by the session.
// Inaccessible attributes stay unknown, including on an older driver.
template<class Read>
[[nodiscard]] inline std::string usb4_driver_state(const std::string& config, Read read) {
    const std::string module = "/sys/module/thunderbolt_stream/parameters/";
    const auto value = [&](const std::string& path) {
        const auto text = read(path);
        return text.empty() ? std::string("unknown") : text;
    };
    const auto boolean = [](std::string_view text) {
        if (text == "1" || text == "Y" || text == "y") return 1;
        if (text == "0" || text == "N" || text == "n") return 0;
        return -1;
    };
    const auto poll = value(config + "/gpu_poll");
    const auto inherited = value(module + "gpu_poll");
    const auto inferred = boolean(poll == "-1" ? inherited : poll);
    const auto clx = value("/sys/module/thunderbolt/parameters/clx");
    std::string out = "config.gpu_poll=" + poll + " module.gpu_poll=" + inherited +
        " completion_inferred=" + (inferred == 1 ? "poll" : inferred == 0 ? "IRQ" : "unknown") +
        " module.gpu_stall_ms=" + value(module + "gpu_stall_ms") +
        " module.gpu_poll_budget=" + value(module + "gpu_poll_budget") +
        " thunderbolt.clx=" + clx + " config.throttling=" + value(config + "/throttling") +
        " config.latency_qos_us=" + value(config + "/latency_qos_us");
    if (inferred == 0) out += " WARNING: IRQ completion inferred from configuration";
    if (boolean(clx) == 1) out += " WARNING: CLx enabled";
    return out;
}

[[nodiscard]] inline std::string usb4_completion_mode(std::string_view driver_state) {
    constexpr std::string_view key = "completion_inferred=";
    const auto pos = driver_state.find(key);
    if (pos == std::string_view::npos) return "unknown";
    const auto start = pos + key.size();
    const auto end = driver_state.find(' ', start);
    return std::string(driver_state.substr(start, end == std::string_view::npos ? end : end - start));
}

} // namespace strix::dist
