// strix-nemochonk-rot-lut-pack: convert planar MXFP4+E8M0 Flash-422B expert layer files (moe-XX.bin)
// into NCRTLT01 rot-lut layer files (moe-XX.rotlut) at 225, 275, or 325 (2.25 / 2.75 / 3.25 bpw, H64).
//
// Single-layer example (RTX PRO 6000 CUDA coder):
//   strix-nemochonk-rot-lut-pack --in /data/moe-00.bin --out /out/moe-00.rotlut --bits 325 --cuda
// Directory example (pack 1 layer first, or omit --layer to pack all 36):
//   strix-nemochonk-rot-lut-pack --in-dir /data/experts --out-dir /out/rotlut325 --bits 325 --layer 0 --cuda
// EP2 slice example:
//   strix-nemochonk-rot-lut-pack --in-dir /data/experts --out-dir /out/r0 --bits 275 --first-expert 0 --expert-count 256 --cuda
#include "strix/nemochonk/rot_lut_experts.hpp"
#include "strix/weight/rot_lut_pack_cuda.hpp"
#include "strix/weight/rot_lut_pack_hip.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace nc = strix::nemochonk::rot_lut;
namespace rl_cuda = strix::weight::rot_lut::cuda_pack;
namespace rl_hip = strix::weight::rot_lut::hip_pack;

struct Args {
    std::string in_file, out_file, in_dir, out_dir;
    nc::Bits bits = nc::Bits::b325;
    std::optional<std::uint32_t> layer;
    std::uint32_t first_expert = 0U;
    std::uint32_t expert_count = nc::kExperts;
    std::uint32_t hidden = nc::kHidden;
    std::uint32_t latent = nc::kLatent;
    bool cuda = false;
    int cuda_device = 0;
    bool hip = false;
    int hip_device = 0;
};

[[noreturn]] void usage(const std::string& why) {
    throw std::invalid_argument(
        why +
        "\nusage: strix-nemochonk-rot-lut-pack (--in moe-XX.bin --out moe-XX.rotlut | --in-dir DIR --out-dir DIR) "
        "--bits 225|275|325 [--layer N] [--first-expert E] [--expert-count N] [--hidden H] [--latent L] "
        "[--cuda|--cuda-device N|--hip|--hip-device N]");
}

std::uint32_t parse_u32(const char* key, const std::string& text) {
    char* end = nullptr;
    const unsigned long long v = std::strtoull(text.c_str(), &end, 10);
    if (end == text.c_str() || *end != '\0' || v > 0xffffffffULL) usage(std::string("bad integer for ") + key + ": " + text);
    return static_cast<std::uint32_t>(v);
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        const auto val = [&]() -> std::string {
            if (i + 1 >= argc) usage("missing value for " + key);
            return argv[++i];
        };
        if (key == "--in") a.in_file = val();
        else if (key == "--out") a.out_file = val();
        else if (key == "--in-dir") a.in_dir = val();
        else if (key == "--out-dir") a.out_dir = val();
        else if (key == "--bits") {
            const auto b = nc::parse_bits(val());
            if (!b) usage("--bits must be 225, 275, or 325");
            a.bits = *b;
        } else if (key == "--layer") {
            const auto l = parse_u32("--layer", val());
            if (l >= nc::kMoeLayers) usage("--layer must be in [0, 35]");
            a.layer = l;
        } else if (key == "--first-expert") a.first_expert = parse_u32("--first-expert", val());
        else if (key == "--expert-count") a.expert_count = parse_u32("--expert-count", val());
        else if (key == "--hidden") a.hidden = parse_u32("--hidden", val());
        else if (key == "--latent") a.latent = parse_u32("--latent", val());
        else if (key == "--cuda") a.cuda = true;
        else if (key == "--cuda-device") {
            a.cuda = true;
            a.cuda_device = static_cast<int>(parse_u32("--cuda-device", val()));
        } else if (key == "--hip") a.hip = true;
        else if (key == "--hip-device") {
            a.hip = true;
            a.hip_device = static_cast<int>(parse_u32("--hip-device", val()));
        } else usage("unknown argument: " + key);
    }
    const bool single = !a.in_file.empty() || !a.out_file.empty();
    const bool dir = !a.in_dir.empty() || !a.out_dir.empty();
    if (single == dir) usage("specify either (--in and --out) or (--in-dir and --out-dir)");
    if (single && (a.in_file.empty() || a.out_file.empty())) usage("--in and --out must both be set");
    if (dir && (a.in_dir.empty() || a.out_dir.empty())) usage("--in-dir and --out-dir must both be set");
    if (a.expert_count == 0U || a.hidden % 64U != 0U || a.latent % 64U != 0U)
        usage("expert-count must be > 0 and hidden/latent must be multiples of 64");
    if (a.cuda && a.hip) usage("choose only one of --cuda or --hip");
    if (a.cuda && !rl_cuda::compiled())
        throw std::invalid_argument("--cuda requested but this build lacks CUDA coder (-DSTRIX_ENABLE_CUDA=ON)");
    if (a.hip && !rl_hip::compiled())
        throw std::invalid_argument("--hip requested but this build lacks HIP coder (-DSTRIX_ENABLE_HIP_RUNTIME=ON)");
    return a;
}

template <class Codec>
void pack_matrix_cpu(std::span<const float> w,
                     std::uint32_t rows,
                     std::uint32_t cols,
                     std::vector<std::uint8_t>& out_tiles) {
    const typename Codec::Shape shape{rows, cols, 1U};
    const auto img = Codec::pack(shape, w);
    const auto raw = Codec::bytes(img);
    out_tiles.insert(out_tiles.end(), raw.begin(), raw.end());
}

void pack_matrix(const Args& a,
                 std::span<const float> w,
                 std::uint32_t rows,
                 std::uint32_t cols,
                 std::vector<std::uint8_t>& out_tiles) {
    const auto bits_u = static_cast<unsigned>(a.bits);
    if (a.cuda) {
        rl_cuda::PairCoderOptions opt;
        opt.device = a.cuda_device;
        rl_cuda::PairCoderResult res;
        rl_cuda::code_pair_matrix(w, rows, cols, opt, res, bits_u);
        out_tiles.insert(out_tiles.end(), res.payload.begin(), res.payload.end());
        return;
    }
    if (a.hip) {
        rl_hip::PairCoderOptions opt;
        opt.device = a.hip_device;
        rl_hip::PairCoderResult res;
        rl_hip::code_pair_matrix(w, rows, cols, opt, res, bits_u);
        out_tiles.insert(out_tiles.end(), res.payload.begin(), res.payload.end());
        return;
    }
    switch (a.bits) {
    case nc::Bits::b225: pack_matrix_cpu<nc::Codec225>(w, rows, cols, out_tiles); return;
    case nc::Bits::b275: pack_matrix_cpu<nc::Codec275>(w, rows, cols, out_tiles); return;
    case nc::Bits::b325: pack_matrix_cpu<nc::Codec325>(w, rows, cols, out_tiles); return;
    }
}

void pack_one_layer(const Args& a, const std::string& in_path, const std::string& out_path) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t w1_planar = static_cast<std::size_t>(nc::planar_mxfp4_matrix_bytes(a.hidden, a.latent));
    const std::size_t w2_planar = static_cast<std::size_t>(nc::planar_mxfp4_matrix_bytes(a.latent, a.hidden));
    const std::size_t stride = w1_planar + w2_planar;
    const auto expected = nc::byte_summary(a.bits, a.expert_count, a.hidden, a.latent, 1U);

    std::ifstream in(in_path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + in_path);
    if (a.first_expert > 0U)
        in.seekg(static_cast<std::streamoff>(std::uint64_t{a.first_expert} * stride));

    std::vector<std::uint8_t> raw(stride);
    std::vector<float> w_fp32(std::size_t{a.hidden} * a.latent);
    std::vector<std::uint8_t> w1_tiles;
    std::vector<std::uint8_t> w2_tiles;
    w1_tiles.reserve(static_cast<std::size_t>(expected.w1_bytes));
    w2_tiles.reserve(static_cast<std::size_t>(expected.w2_bytes));

    for (std::uint32_t e = 0U; e < a.expert_count; ++e) {
        in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(stride));
        if (static_cast<std::size_t>(in.gcount()) != stride)
            throw std::runtime_error("short read on " + in_path + " at expert " + std::to_string(a.first_expert + e));

        nc::decode_planar_mxfp4_matrix(std::span<const std::uint8_t>(raw.data(), w1_planar), a.hidden, a.latent, w_fp32);
        pack_matrix(a, w_fp32, a.hidden, a.latent, w1_tiles);

        nc::decode_planar_mxfp4_matrix(std::span<const std::uint8_t>(raw.data() + w1_planar, w2_planar), a.latent, a.hidden, w_fp32);
        pack_matrix(a, w_fp32, a.latent, a.hidden, w2_tiles);
    }

    nc::write_layer_file(out_path, a.bits, a.first_expert, a.expert_count, a.hidden, a.latent, w1_tiles, w2_tiles);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double mib = static_cast<double>(nc::kHeaderBytes + w1_tiles.size() + w2_tiles.size()) / (1024.0 * 1024.0);
    std::printf("{\"in\":\"%s\",\"out\":\"%s\",\"bits\":%u,\"backend\":\"%s\",\"experts\":[%u,%u),\"bytes\":%llu,"
                "\"mib\":%.2f,\"seconds\":%.3f}\n",
                in_path.c_str(), out_path.c_str(), static_cast<unsigned>(a.bits),
                a.cuda ? "cuda" : (a.hip ? "hip" : "cpu"),
                a.first_expert, a.first_expert + a.expert_count,
                static_cast<unsigned long long>(nc::kHeaderBytes + w1_tiles.size() + w2_tiles.size()),
                mib, sec);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args a = parse(argc, argv);
        if (!a.in_file.empty()) {
            pack_one_layer(a, a.in_file, a.out_file);
            return 0;
        }
        std::filesystem::create_directories(a.out_dir);
        const std::uint32_t begin = a.layer ? *a.layer : 0U;
        const std::uint32_t end = a.layer ? (*a.layer + 1U) : nc::kMoeLayers;
        for (std::uint32_t l = begin; l < end; ++l) {
            char in_name[32], out_name[32];
            std::snprintf(in_name, sizeof(in_name), "moe-%02u.bin", l);
            std::snprintf(out_name, sizeof(out_name), "moe-%02u.rotlut", l);
            pack_one_layer(a, (std::filesystem::path(a.in_dir) / in_name).string(),
                           (std::filesystem::path(a.out_dir) / out_name).string());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-nemochonk-rot-lut-pack: %s\n", e.what());
        return 1;
    }
}
