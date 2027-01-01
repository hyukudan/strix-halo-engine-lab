#pragma once

#include <string>

#if defined(__linux__)
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <locale>
#include <sstream>
#endif

namespace strix::dist::usb4 {

#if defined(__linux__)
struct LinkDirection {
    double speed = 0;
    int lanes = 0;
    bool slow() const { return speed < 20 || lanes < 2; }
};

inline bool read_direction(const std::filesystem::path& dir, const std::string& prefix, LinkDirection& link) {
    std::ifstream speed(dir / (prefix + "_speed"));
    std::ifstream lanes(dir / (prefix + "_lanes"));
    speed.imbue(std::locale::classic());
    lanes.imbue(std::locale::classic());
    std::string unit, extra;
    return (speed >> link.speed >> unit) && unit == "Gb/s" && link.speed > 0 && !(speed >> extra)
        && (lanes >> link.lanes) && link.lanes > 0 && !(lanes >> extra);
}

inline void check_link_speeds(const std::string& root, std::ostream& warnings) {
    std::error_code ec;
    for (std::filesystem::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        const auto& dir = it->path();
        // Routers and services share the bus with peer hosts.
        std::ifstream event(dir / "uevent");
        std::string line;
        while (std::getline(event, line) && line != "DEVTYPE=thunderbolt_xdomain") {}
        if (line != "DEVTYPE=thunderbolt_xdomain") continue;

        LinkDirection rx, tx;
        if (!read_direction(dir, "rx", rx) || !read_direction(dir, "tx", tx) || (!rx.slow() && !tx.slow())) continue;
        std::string name;
        std::getline(std::ifstream(dir / "device_name"), name);
        for (char& c : name) if (static_cast<unsigned char>(c) < 32 || c == 127) c = '?';
        warnings << "warning: USB4 peer " << dir.filename().string();
        if (!name.empty()) warnings << " (" << name << ')';
        warnings << " below Gen 3 x2 (40 Gb/s): RX " << rx.speed << " Gb/s x " << rx.lanes
                 << ", TX " << tx.speed << " Gb/s x " << tx.lanes << '\n';
    }
}
#endif

inline void warn_link_speeds(const std::string& root) noexcept {
#if defined(__linux__)
    // Multiple ranks or transports can share a process. Never block startup on diagnostics.
    static const bool checked = [&] {
        try {
            std::ostringstream warnings;
            check_link_speeds(root, warnings);
            if (warnings.tellp() > 0) std::fputs(warnings.str().c_str(), stderr);
        } catch (...) {
            // Sysfs is optional and peers can disappear during enumeration.
        }
        return true;
    }();
    (void)checked;
#else
    (void)root;
#endif
}

} // namespace strix::dist::usb4
