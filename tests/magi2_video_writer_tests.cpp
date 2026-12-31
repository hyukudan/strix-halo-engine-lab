#include "strix/models/magi2/magi2_video_writer.hpp"
#include "strix/models/magi2/magi2_turbovaed.hpp"
#include <functional>
#include <random>
#include <sstream>

namespace fs = std::filesystem;
using strix::magi2::VideoWriter;

static void check(bool ok) {
    if (!ok)
        throw std::runtime_error("video writer check failed");
}

template<class F> static void rejects(F f) {
    try {
        f();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("expected video failure");
}

// Sparse all-zero F32 export exercises the public loader and full CPU graph.
static void checkpoint(const fs::path &path) {
    std::uint64_t offset = 0;
    std::ostringstream json;
    json << '{';
    for (const auto &[name, dims] : strix::magi2::turbo_detail::layout()) {
        if (offset)
            json << ',';
        json << '"' << name << R"(":{"dtype":"F32","shape":[)";
        std::uint64_t bytes = 4;
        for (auto dim : dims) {
            if (bytes != 4)
                json << ',';
            json << dim;
            bytes *= dim;
        }
        json << R"(],"data_offsets":[)" << offset << ',' << offset + bytes << "]}";
        offset += bytes;
    }
    json << '}';
    const auto header = json.str();
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    const std::uint64_t size = header.size();
    out.write(reinterpret_cast<const char *>(&size), 8);
    out << header;
    out.close();
    fs::resize_file(path, 8 + size + offset);
}

static void decode(const fs::path &dir) {
    const auto model = dir / "synthetic.safetensors";
    checkpoint(model);
    strix::magi2::TurboVAEDCpu decoder(model);
    VideoWriter out(32, 16, dir / "frames");
    decoder.decode(std::vector<std::uint16_t>(48 * 2 * 2), 2, 1, 2, std::ref(out));
    out.finish();
    for (int i = 0; i < 5; ++i) {
        std::ifstream in(dir / "frames" / ("frame_00000" + std::to_string(i) + ".ppm"), std::ios::binary);
        std::string contents(std::istreambuf_iterator<char>{in}, {});
        check(contents == "P6\n32 16\n255\n" + std::string(32 * 16 * 3, 127));
    }
    check(!fs::exists(dir / "frames/frame_000005.ppm"));
}

int main(int argc, char **argv) {
    const auto dir = fs::temp_directory_path() / ("magi2-" + std::to_string(std::random_device{}()));
    check(fs::create_directory(dir));
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } cleanup{dir};
    std::ostringstream stream;
    rejects([&] { VideoWriter invalid(0, 1, stream); });
    VideoWriter raw(1, 1, stream);
    const std::uint8_t pixels[]{0, 10, 255, 13, 1, 2};
    rejects([&] { raw(0, 1, pixels); });
    raw(0, 2, pixels);
    rejects([&] { raw(0, 2, pixels); });
    raw(2, 2, pixels);
    raw.finish();
    rejects([&] { raw(4, 2, pixels); });
    const std::string bytes(reinterpret_cast<const char *>(pixels), sizeof pixels);
    check(stream.str() == bytes + bytes);
#ifdef __linux__
    const auto movie = dir / "clip ; $(false).mp4";
    rejects([&] { VideoWriter invalid(16, 16, "ffmpeg", movie, 24); });
    rejects([&] {
        VideoWriter failed(16, 16, "/bin/false", movie, 24);
        failed(0, 2, std::vector<std::uint8_t>(1536));
        failed.finish();
    });
    if (argc == 2) {
        VideoWriter mp4(16, 16, argv[1], movie, 24);
        mp4(0, 2, std::vector<std::uint8_t>(1536, 127));
        mp4.finish();
        check(fs::file_size(movie) > 32);
        std::ifstream in(movie, std::ios::binary);
        char header[8];
        check(in.read(header, 8) && std::string(header + 4, 4) == "ftyp");
        return 0;
    }
#else
    (void)argc;
    (void)argv;
#endif
    decode(dir);
}
