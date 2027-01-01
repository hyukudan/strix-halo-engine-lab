#include "strix/dist/usb4_link_speed.hpp"

#if defined(__linux__)
#include <unistd.h>

int main() {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / ("usb4-test-" + std::to_string(getpid()));
    const auto peer = root / "1-1";
    if (!fs::create_directory(root)) return 1;
    fs::create_directory(peer);
    auto scan = [&] {
        std::ostringstream out;
        strix::dist::usb4::check_link_speeds(root.string(), out);
        return out.str();
    };
    std::ofstream(peer / "uevent") << "DRIVER=test\nDEVTYPE=thunderbolt_xdomain\n";
    std::ofstream(peer / "device_name") << "Test peer\n";
    std::ofstream(peer / "rx_speed") << "10.0 Gb/s\n";
    std::ofstream(peer / "rx_lanes") << "2\n";
    std::ofstream(peer / "tx_speed") << "20.0 Gb/s\n";
    bool ok = scan().empty();
    std::ofstream(peer / "tx_lanes") << "2\n";
    const auto slow = scan();
    ok &= slow.find("1-1 (Test peer)") != std::string::npos && slow.find("RX 10 Gb/s x 2") != std::string::npos;
    std::ofstream(peer / "rx_speed") << "20.0 Gb/s\n";
    ok &= scan().empty();
    std::ofstream(peer / "tx_lanes") << "1\n";
    ok &= scan().find("TX 20 Gb/s x 1") != std::string::npos;
    std::ofstream(peer / "uevent") << "DEVTYPE=thunderbolt_device\n";
    ok &= scan().empty();
    fs::remove_all(root);
    return ok && scan().empty() ? 0 : 1;
}
#else
int main() { strix::dist::usb4::warn_link_speeds(""); }
#endif
