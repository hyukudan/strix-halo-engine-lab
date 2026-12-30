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
// --layer-bits takes one comma-separated width per selected layer, in output order.
// CPU selection uses two single-window MomentSets from a common token stream.
// Inputs are L.E.w1 and L.E.w2 (decimal layer and absolute expert, no padding).
// --cone-tau shrinks toward each input's own diagonal.
#include "strix/weight/calib_moments.hpp"
#include "strix/weight/rot_lut_calib_guard.hpp"
#include "strix/weight/rot_lut_mixed_arena_plan.hpp"
#include "strix/weight/rot_lut_pack_build.hpp"
#include "strix/weight/rot_lut_pack_cuda.hpp"
#include "strix/weight/rot_lut_pack_hip.hpp"

#include "strix/serve/json.hpp"
#include "strix/weight/rot_lut_sensitivity.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace nc = strix::nemochonk::rot_lut;
namespace rl_cuda = strix::weight::rot_lut::cuda_pack;
namespace rl_hip = strix::weight::rot_lut::hip_pack;

namespace rl = strix::weight::rot_lut;
namespace stats = strix::weight::calib;

using rl::sensitivity::SensitivityTable;
constexpr std::array<unsigned, 3> kAllowedWidths{225U, 275U, 325U};

struct Args {
    std::string sensitivity_file;
    std::vector<unsigned> widths;
    double bpw_per_score = 0.0;
    std::string moments, heldout;
    std::optional<std::uint32_t> fit_start, test_start;
    std::optional<double> damp, tau;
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
        "[[--bits 225|275|325] [--sensitivity FILE [--bpw-per-score N]] | --layer-bits CSV] "
        "[--moments FIT --heldout-moments TEST --fit-start N --test-start N [--damp D] [--cone-tau T]] "
        "[--layer N] [--first-expert E] [--expert-count N] [--hidden H] [--latent L] "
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
    bool fixed = false;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        const auto val = [&]() -> std::string {
            if (i + 1 >= argc) usage("missing value for " + key);
            if (!*argv[++i]) usage("empty value for " + key);
            return argv[i];
        };
        const auto number = [&]() {
            const auto text = val();
            char* end = nullptr;
            const double value = std::strtod(text.c_str(), &end);
            if (end == text.c_str() || *end || !std::isfinite(value)) usage("bad number for " + key);
            return value;
        };
        if (key == "--moments") a.moments = val();
        else if (key == "--heldout-moments") a.heldout = val();
        else if (key == "--fit-start") a.fit_start = parse_u32("--fit-start", val());
        else if (key == "--test-start") a.test_start = parse_u32("--test-start", val());
        else if (key == "--damp") a.damp = number();
        else if (key == "--cone-tau") a.tau = number();
        else if (key == "--bpw-per-score") a.bpw_per_score = number();
        else if (key == "--sensitivity") {
            if (!a.sensitivity_file.empty()) usage("duplicate --sensitivity");
            a.sensitivity_file = val();
        } else if (key == "--layer-bits") {
            if (!a.widths.empty()) usage("duplicate --layer-bits");
            const auto csv = val();
            std::size_t start = 0;
            for (;;) {
                const auto comma = csv.find(',', start);
                const auto bits = nc::parse_bits(csv.substr(start, comma - start));
                if (!bits) usage("invalid --layer-bits width");
                a.widths.push_back(static_cast<unsigned>(*bits));
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        } else if (key == "--in") a.in_file = val();
        else if (key == "--out") a.out_file = val();
        else if (key == "--in-dir") a.in_dir = val();
        else if (key == "--out-dir") a.out_dir = val();
        else if (key == "--bits") {
            const auto b = nc::parse_bits(val());
            if (!b) usage("--bits must be 225, 275, or 325");
            fixed = true;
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
    if (a.bpw_per_score != 0 && a.sensitivity_file.empty()) usage("--bpw-per-score requires --sensitivity");
    if (!a.sensitivity_file.empty()) {
        if (!a.widths.empty()) usage("--sensitivity conflicts with --layer-bits");
        if (single && !a.layer) usage("single-file sensitivity requires --layer");
    }
    if (a.first_expert >= nc::kExperts || a.expert_count > nc::kExperts - a.first_expert)
        usage("expert range exceeds layer");
    if (!a.hidden || !a.latent || a.expert_count == 0U || a.hidden % 64U != 0U || a.latent % 64U != 0U)
        usage("expert-count must be > 0 and hidden/latent must be positive multiples of 64");
    if (fixed && !a.widths.empty()) usage("--bits conflicts with --layer-bits");
    if (!a.moments.empty() || !a.heldout.empty() || a.fit_start || a.test_start || a.damp || a.tau) {
        if (a.cuda || a.hip) usage("calibration selection requires CPU coding");
        if (single && !a.layer) usage("single-file calibration requires --layer");
        if (a.moments.empty() || a.heldout.empty() || !a.fit_start || !a.test_start)
            usage("calibration requires both moment files and both window starts");
    }
    if (a.cuda && a.hip) usage("choose only one of --cuda or --hip");
    if (a.cuda && !rl_cuda::compiled())
        throw std::invalid_argument("--cuda requested but this build lacks CUDA coder (-DSTRIX_ENABLE_CUDA=ON)");
    if (a.hip && !rl_hip::compiled())
        throw std::invalid_argument("--hip requested but this build lacks HIP coder (-DSTRIX_ENABLE_HIP_RUNTIME=ON)");
    return a;
}

std::pair<unsigned, unsigned> resolve_layer_bits(const SensitivityTable& table, std::uint32_t layer,
                                                 unsigned fallback, double scale) {
    const auto common = table.bits_for("layer." + std::to_string(layer), "", kAllowedWidths, layer, "moe", scale);
    const auto w1_opt = table.bits_for("", "", kAllowedWidths, layer, "w1", scale);
    const auto w2_opt = table.bits_for("", "", kAllowedWidths, layer, "w2", scale);
    // Preserve legacy one-sided table inheritance when only w1 or only w2 is specified and no layer.N row exists.
    const unsigned base = common.value_or(fallback);
    const unsigned w1 = w1_opt.value_or(common.has_value() ? base : w2_opt.value_or(base));
    const unsigned w2 = w2_opt.value_or(common.has_value() ? base : w1_opt.value_or(base));
    if (!nc::valid_bits(w1)) throw std::invalid_argument("unsupported W1 width " + std::to_string(w1));
    if (!nc::valid_bits(w2)) throw std::invalid_argument("unsupported W2 width " + std::to_string(w2));
    return {w1, w2};
}

struct Calibration {
    rl::calib::Damping damping;
    stats::MomentSet fit, test;
    rl::calib::Window training, evaluation;

    static rl::calib::Window window(const stats::MomentSet& set, std::uint32_t start) {
        const auto& windows = set.provenance().windows();
        if (windows.size() != 1) usage("expected one window per moments file");
        return {0, start, start + windows.front().tokens};
    }

    Calibration(const Args& a, const std::string& prefix)
        : damping(rl::calib::damping(a.damp.value_or(rl::calib::kDefaultDamp), a.tau.has_value())),
          fit(stats::MomentSet::read_packed_prefix(a.moments, prefix)), test(stats::MomentSet::read_packed_prefix(a.heldout, prefix)),
          training(window(fit, *a.fit_start)), evaluation(window(test, *a.test_start)) {
        stats::require_separation(fit.provenance(), nullptr, test.provenance());
    }
};

template <class Codec, class Format>
bool pack_matrix_cpu(const Args& a, const Calibration* calibration, const std::string& name,
                     std::span<const float> w, std::uint32_t rows, std::uint32_t cols,
                     std::vector<std::uint8_t>& out_tiles) {
    const auto image = Codec::pack({rows, cols, 1U}, w);
    const auto plain = Codec::bytes(image);
    if (calibration) {
        const auto& c = *calibration;
        const auto* fit = c.fit.find(name);
        const auto* test = c.test.find(name);
        if (!fit || !test || fit->width != cols || test->width != cols)
            throw std::invalid_argument(name + ": missing or mismatched moments");
        stats::require_rows(*fit, "training");
        stats::require_rows(*test, "held-out");
        auto h = fit->expand_full();
        if (a.tau) {
            rl::calib::validate_shrinkage(fit->effective_rows(), *a.tau);
            h = rl::build::cone_moments_effective(h, fit->effective_rows(), {}, cols, *a.tau,
                                                 c.damping.cone, rl::calib::ConeTarget::own_diagonal);
        }
        const rl::build::Recipe recipe{};
        const auto factor = rl::build::make_pair_factor(std::move(h), cols, c.damping.factor,
                                                       recipe.threads, recipe.act_order);
        auto candidate = rl::build::code_pair_matrix<Format>(w, rows, cols, factor, recipe);
        auto heldout = test->expand_full();
        for (std::size_t i = 0; i < cols; ++i)
            for (std::size_t j = 0; j < i; ++j) heldout[j * cols + i] = heldout[i * cols + j];
        std::vector<float> decoded(w.size());
        const auto error = [&](const auto& bytes) {
            Format::unpack(bytes, decoded);
            double sum = 0;
            for (std::size_t i = 0; i < w.size(); i += cols)
                sum += rl::calib::output_error(w.data() + i, decoded.data() + i, cols, heldout.data());
            return sum;
        };
        const rl::calib::Comparison comparison{c.evaluation, error(plain), error(candidate.entry.payload)};
        const bool selected = rl::calib::prefer_calibrated({&c.training, 1}, {&comparison, 1});
        std::fprintf(stderr, "%s plain=%g calibrated=%g selected=%s\n", name.c_str(), comparison.plain_error,
                     comparison.calibrated_error, selected ? "calibrated" : "plain");
        if (selected) {
            const auto& payload = candidate.entry.payload;
            out_tiles.insert(out_tiles.end(), payload.begin(), payload.end());
            return true;
        }
    }
    out_tiles.insert(out_tiles.end(), plain.begin(), plain.end());
    return false;
}

bool pack_matrix(const Args& a, nc::Bits bits, const Calibration* calibration, const std::string& name,
                 std::span<const float> w,
                 std::uint32_t rows,
                 std::uint32_t cols,
                 std::vector<std::uint8_t>& out_tiles) {
    const auto bits_u = static_cast<unsigned>(bits);
    if (a.cuda) {
        rl_cuda::PairCoderOptions opt;
        opt.device = a.cuda_device;
        rl_cuda::PairCoderResult res;
        rl_cuda::code_pair_matrix(w, rows, cols, opt, res, bits_u);
        out_tiles.insert(out_tiles.end(), res.payload.begin(), res.payload.end());
        return false;
    }
    if (a.hip) {
        rl_hip::PairCoderOptions opt;
        opt.device = a.hip_device;
        rl_hip::PairCoderResult res;
        rl_hip::code_pair_matrix(w, rows, cols, opt, res, bits_u);
        out_tiles.insert(out_tiles.end(), res.payload.begin(), res.payload.end());
        return false;
    }
    switch (bits) {
    case nc::Bits::b225:
        return pack_matrix_cpu<nc::Codec225, rl::build::PairFormat225>(a, calibration, name, w, rows, cols, out_tiles);
    case nc::Bits::b275:
        return pack_matrix_cpu<nc::Codec275, rl::build::PairFormat275>(a, calibration, name, w, rows, cols, out_tiles);
    case nc::Bits::b325:
        return pack_matrix_cpu<nc::Codec325, rl::build::PairFormat325>(a, calibration, name, w, rows, cols, out_tiles);
    }
    throw std::invalid_argument("unsupported rot-lut width");
}

void pack_one_layer(const Args& a, const Calibration* calibration, std::uint32_t layer,
                    nc::Bits w2_bits, const std::string& in_path, const std::string& out_path) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t w1_planar = static_cast<std::size_t>(nc::planar_mxfp4_matrix_bytes(a.hidden, a.latent));
    const std::size_t w2_planar = static_cast<std::size_t>(nc::planar_mxfp4_matrix_bytes(a.latent, a.hidden));
    const std::size_t stride = w1_planar + w2_planar;
    const auto expected = nc::byte_summary(a.bits, a.expert_count, a.hidden, a.latent, 1U);
    const auto w2_bytes = nc::byte_summary(w2_bits, a.expert_count, a.hidden, a.latent, 1U).w2_bytes;

    std::ifstream in(in_path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + in_path);
    if (a.first_expert > 0U)
        in.seekg(static_cast<std::streamoff>(std::uint64_t{a.first_expert} * stride));

    std::vector<std::uint8_t> raw(stride);
    std::vector<float> w_fp32(std::size_t{a.hidden} * a.latent);
    std::vector<std::uint8_t> w1_tiles;
    std::vector<std::uint8_t> w2_tiles;
    w1_tiles.reserve(static_cast<std::size_t>(expected.w1_bytes));
    w2_tiles.reserve(static_cast<std::size_t>(w2_bytes));

    std::size_t calibrated = 0;
    for (std::uint32_t e = 0U; e < a.expert_count; ++e) {
        in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(stride));
        if (static_cast<std::size_t>(in.gcount()) != stride)
            throw std::runtime_error("short read on " + in_path + " at expert " + std::to_string(a.first_expert + e));

        nc::decode_planar_mxfp4_matrix(std::span<const std::uint8_t>(raw.data(), w1_planar), a.hidden, a.latent, w_fp32);
        const auto prefix = std::to_string(layer) + "." + std::to_string(a.first_expert + e);
        calibrated += pack_matrix(a, a.bits, calibration, prefix + ".w1", w_fp32, a.hidden, a.latent, w1_tiles);

        nc::decode_planar_mxfp4_matrix(std::span<const std::uint8_t>(raw.data() + w1_planar, w2_planar), a.latent, a.hidden, w_fp32);
        calibrated += pack_matrix(a, w2_bits, calibration, prefix + ".w2", w_fp32, a.latent, a.hidden, w2_tiles);
    }

    if (w1_tiles.size() != expected.w1_bytes || w2_tiles.size() != w2_bytes)
        throw std::runtime_error("coded payload differs from planned layer size");
    nc::write_layer_file(out_path, a.bits, a.first_expert, a.expert_count, a.hidden, a.latent, w1_tiles, w2_tiles, w2_bits);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double mib = static_cast<double>(nc::kHeaderBytes + w1_tiles.size() + w2_tiles.size()) / (1024.0 * 1024.0);
    std::printf("{\"in\":%s,\"out\":%s,\"bits\":%u,\"w2_bits\":%u,\"backend\":\"%s\",\"calibrated\":%s,\"calibrated_matrices\":%zu,\"experts\":[%u,%u],"
                "\"bytes\":%llu,\"mib\":%.2f,\"seconds\":%.3f}\n",
                strix::serve::Json(in_path).dump().c_str(), strix::serve::Json(out_path).dump().c_str(), static_cast<unsigned>(a.bits),
                static_cast<unsigned>(w2_bits), a.cuda ? "cuda" : (a.hip ? "hip" : "cpu"),
                calibrated == 2ULL * a.expert_count ? "true" : "false", calibrated,
                a.first_expert, a.first_expert + a.expert_count,
                static_cast<unsigned long long>(nc::kHeaderBytes + w1_tiles.size() + w2_tiles.size()),
                mib, sec);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args a = parse(argc, argv);
        const auto begin = a.layer.value_or(0U);
        const auto count = a.layer || !a.in_file.empty() ? 1U : nc::kMoeLayers;
        const auto fallback = static_cast<unsigned>(a.bits);
        if (a.widths.empty()) a.widths.assign(count, fallback);
        if (a.widths.size() != count) usage("expected one width per selected layer");
        auto w2_widths = a.widths;
        if (!a.sensitivity_file.empty()) {
            SensitivityTable table;
            std::string err;
            if (!SensitivityTable::load_file(a.sensitivity_file, table, &err)) throw std::runtime_error(err);
            for (std::uint32_t i = 0; i < count; ++i) {
                const auto [w1, w2] = resolve_layer_bits(table, begin + i, fallback, a.bpw_per_score);
                a.widths[i] = w1;
                w2_widths[i] = w2;
            }
        }
        // Each uniform arena has two equal-size banks. Validate both plans (including
        // shape and overflow checks) before writing any layer.
        const auto first = rl::mixed::plan(a.widths, a.hidden, a.latent, a.expert_count);
        const auto second = rl::mixed::plan(w2_widths, a.hidden, a.latent, a.expert_count);
        if (a.in_file.empty()) std::filesystem::create_directories(a.out_dir);
        for (std::uint32_t l = begin; l < begin + count; ++l) {
            const auto& w1 = first.arenas.at(first.layers.at(l - begin).arena);
            const auto& w2 = second.arenas.at(second.layers.at(l - begin).arena);
            a.bits = static_cast<nc::Bits>(w1.width);
            const auto w2_bits = static_cast<nc::Bits>(w2.width);
            std::optional<Calibration> calibration;
            if (!a.moments.empty()) calibration.emplace(a, std::to_string(l) + ".");
            const auto* selection = calibration ? &*calibration : nullptr;
            if (!a.in_file.empty()) {
                pack_one_layer(a, selection, l, w2_bits, a.in_file, a.out_file);
                return 0;
            }
            char in_name[32], out_name[32];
            std::snprintf(in_name, sizeof(in_name), "moe-%02u.bin", l);
            std::snprintf(out_name, sizeof(out_name), "moe-%02u.rotlut", l);
            pack_one_layer(a, selection, l, w2_bits, (std::filesystem::path(a.in_dir) / in_name).string(),
                           (std::filesystem::path(a.out_dir) / out_name).string());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-nemochonk-rot-lut-pack: %s\n", e.what());
        return 1;
    }
}
