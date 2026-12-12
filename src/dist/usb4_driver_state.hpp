#pragma once

#include <string>
#include <string_view>

namespace strix::dist {

// ConfigFS is per endpoint. -1 inherits the module setting at open.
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
    const auto effective = boolean(poll == "-1" ? inherited : poll);
    const auto clx = value("/sys/module/thunderbolt/parameters/clx");
    std::string out = "gpu_poll=" + poll + " module.gpu_poll=" + inherited +
        " completion=" + (effective == 1 ? "poll" : effective == 0 ? "IRQ" : "unknown") +
        " gpu_stall_ms=" + value(module + "gpu_stall_ms") +
        " gpu_poll_budget=" + value(module + "gpu_poll_budget") +
        " thunderbolt.clx=" + clx + " throttling=" + value(config + "/throttling") +
        " latency_qos_us=" + value(config + "/latency_qos_us");
    if (effective == 0) out += " WARNING: IRQ completion";
    if (boolean(clx) == 1) out += " WARNING: CLx enabled";
    return out;
}

} // namespace strix::dist
