#include "h3/cuda/image_route.hpp"

#include <cstdio>

using strix::h3::cuda::image_route;

int main(int argc, char**) {
    const bool enabled = argc > 1;
    const auto bench = image_route("", true, 2, true);
    if (bench.device_euler != enabled || bench.residual_rms != enabled ||
        bench.tags.size() != 2 || !bench.text.empty() || image_route("", true, 1, false).residual_rms)
        return 1;
    const std::string file = enabled ? "route-on.h3te" : "route-off.h3te";
    auto refused = [](const std::string& path, bool synthetic = false) {
        try { (void)image_route(path, synthetic, 1, true); }
        catch (const std::exception&) { return true; }
        return false;
    };
    if (!refused("") || !refused(file, true)) return 2;
    std::vector<std::uint16_t> text(strix::h3::block::kTextDim, 0x3f80);
    auto write = [&](std::int64_t tag, bool truncate) {
        std::ofstream out(file, std::ios::binary);
        const std::uint64_t counts[]{text.size(), 1};
        out.write("H3TE\1\0\0\0", 8);
        out.write(reinterpret_cast<const char*>(counts), sizeof(counts));
        out.write(reinterpret_cast<const char*>(text.data()), static_cast<std::streamsize>(text.size()*2));
        if (!truncate) out.write(reinterpret_cast<const char*>(&tag), sizeof(tag));
    };
    write(1, false);
    const auto real = image_route(file, false, 256, true);
    if (real.text != text || real.tags != std::vector<std::int64_t>{1}) return 3;
    write(0, false);
    if (!refused(file)) return 4;
    write(1, true);
    if (!refused(file)) return 5;
    text.back() = 0x7fc0;
    write(1, false);
    if (!refused(file)) return 6;
    std::remove(file.c_str());
    return refused(file) ? 0 : 7;
}
