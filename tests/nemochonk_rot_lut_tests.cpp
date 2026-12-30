// Host unit tests for NemoChonk-Flash-422B rot-lut (2.25 / 2.75 / 3.25 bpw, H64) contract:
//   - Shape acceptance, lanes, panels, steps, byte counts, and launch plans for W1=[7168,1536] and W2=[1536,7168]
//     across full (512 experts) and EP2 (256 experts) slices.
//   - Exact Flash-422B total byte budgets across 36 MoE layers vs planar MXFP4+E8M0.
//   - On-disk LayerFileHeader validation and round-trip serialization.
//   - Synthetic planar MXFP4+E8M0 2-matrix expert packing + routed A8 inference round-trip (no 422B weights needed).
#include "strix/core/rot_lut225.hpp"
#include "strix/core/rot_lut225_launch.hpp"
#include "strix/core/rot_lut275.hpp"
#include "strix/core/rot_lut275_launch.hpp"
#include "strix/core/rot_lut325.hpp"
#include "strix/core/rot_lut325_launch.hpp"
#include "strix/nemochonk/rot_lut_experts.hpp"
#include "strix/weight/calib_moments.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

namespace nc = strix::nemochonk::rot_lut;
namespace rp = strix::core::rot_lut_pair;

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << msg << '\n';
    }
}

void test_bits_and_budget() {
    check(nc::parse_bits("225") == nc::Bits::b225, "parse 225");
    check(nc::parse_bits("275") == nc::Bits::b275, "parse 275");
    check(nc::parse_bits("325") == nc::Bits::b325, "parse 325");
    check(!nc::parse_bits("999").has_value(), "reject invalid bits");

    for (const nc::Bits b : {nc::Bits::b225, nc::Bits::b275, nc::Bits::b325}) {
        const auto full = nc::byte_summary(b, nc::kExperts, nc::kHidden, nc::kLatent, nc::kMoeLayers);
        const auto ep2 = nc::byte_summary(b, nc::kExperts / 2U, nc::kHidden, nc::kLatent, nc::kMoeLayers);
        check(full.layer_bytes > 0 && full.total_bytes == full.layer_bytes * nc::kMoeLayers,
              std::string(nc::bits_name(b)) + ": exact layer*36 total");
        check(ep2.total_bytes * 2ULL == full.total_bytes, std::string(nc::bits_name(b)) + ": EP2 exact half");
        check(full.total_bytes < full.mxfp4_total_bytes,
              std::string(nc::bits_name(b)) + ": strictly smaller than MXFP4+E8M0");
        check(full.weights_per_layer == 2ULL * nc::kExperts * nc::kHidden * nc::kLatent,
              std::string(nc::bits_name(b)) + ": exact weights_per_layer");
        const double gib = 1024.0 * 1024.0 * 1024.0;
        std::printf("[budget] %-10s (%.2f bpw): full=%.2f GiB, EP2/rank=%.2f GiB (vs MXFP4 full=%.2f GiB, EP2/rank=%.2f GiB)\n",
                    nc::bits_name(b), nc::bits_per_weight(b),
                    static_cast<double>(full.total_bytes) / gib,
                    static_cast<double>(ep2.total_bytes) / gib,
                    static_cast<double>(full.mxfp4_total_bytes) / gib,
                    static_cast<double>(ep2.mxfp4_total_bytes) / gib);
    }
}

template <class Codec>
void test_shapes_for_codec(nc::Bits bits) {
    const std::string tag = nc::bits_name(bits);
    for (const std::uint32_t experts : {nc::kExperts, nc::kExperts / 2U}) {
        const auto s = nc::make_bank_shapes<typename Codec::Shape>(experts);
        check(s.valid(), tag + ": bank shapes valid for E=" + std::to_string(experts));
        check(s.w1.rows == nc::kHidden && s.w1.columns == nc::kLatent, tag + ": W1 dims");
        check(s.w2.rows == nc::kLatent && s.w2.columns == nc::kHidden, tag + ": W2 dims");
        check(s.w1.lanes() == 8U, tag + ": W1 lanes==8 (cols=1536=24*64)");
        check(s.w2.lanes() == 16U, tag + ": W2 lanes==16 (cols=7168=112*64)");
        check(s.w1.bytes() == s.w2.bytes(), tag + ": W1/W2 equal bytes (transposed shapes)");

        const auto p1 = strix::core::rot_lut325::plan_for(s.w1, 1U, nc::kTopK, false, false);
        const auto p2 = strix::core::rot_lut325::plan_for(s.w2, 1U, nc::kTopK, true, false);
        check(bool(p1), tag + ": W1 routed top-10 plan E=" + std::to_string(experts));
        check(bool(p2), tag + ": W2 routed top-10 slot-input plan E=" + std::to_string(experts));
        check(p1.panels == 1792U && p1.steps == 3U, tag + ": W1 panels=1792 steps=3");
        check(p2.panels == 768U && p2.steps == 7U, tag + ": W2 panels=768 steps=7");
    }
}

void test_apply_sq_clamp() {
    check(nc::apply_sq_clamp(-5.0F, nc::kClamp) == 0.0F, "sq_clamp negative -> 0");
    check(nc::apply_sq_clamp(0.0F, nc::kClamp) == 0.0F, "sq_clamp zero -> 0");
    const float sat = nc::apply_sq_clamp(1000.0F, nc::kClamp);
    check(std::abs(sat - nc::kClamp * nc::kClamp) < 1e-4F, "sq_clamp saturates at clamp^2");
}

void test_layer_filter() {
    using strix::weight::calib::MomentSet;
    MomentSet source;
    const std::vector<std::uint32_t> ids(40, 7);
    source.add_window(ids);
    for (const auto* key : {"10.0.w1", "1.0.w1", "0.0.w2"}) {
        const std::vector<std::string> consumers{key};
        auto& e = source.declare(key, 64, consumers);
        e.rows = 40;
        e.window_rows = {40};
        e.h[64] = 0.125;
    }
    const auto path = std::filesystem::temp_directory_path() / "nemo_rotlut_layer_filter.bin";
    source.write(path.string());
    const auto layer = MomentSet::read_packed_prefix(path.string(), "1.");
    std::filesystem::remove(path);
    check(!layer.find("10.0.w1") && !layer.find("0.0.w2"), "skip unrelated layers");
    const auto* entry = layer.find("1.0.w1");
    check(entry && entry->h.empty() && entry->expand_full() == source.find("1.0.w1")->h,
          "packed layer preserves lower triangle");
}

void test_header_validation() {
    nc::LayerFileHeader h{};
    h.bits = static_cast<std::uint16_t>(nc::Bits::b325);
    h.first_expert = 256U;
    h.expert_count = 256U;
    h.hidden = nc::kHidden;
    h.latent = nc::kLatent;
    const auto sum = nc::byte_summary(nc::Bits::b325, 256U, nc::kHidden, nc::kLatent, 1U);
    h.w1_bytes = sum.w1_bytes;
    h.w2_bytes = sum.w2_bytes;
    std::string err;
    check(nc::validate_header(h, &err), "valid EP2 header accepted: " + err);

    auto split = h;
    split.version = nc::kSplitVersion;
    split.flags = 225;
    check(!nc::validate_header(split), "reject W2 size for wrong codec");
    split.w2_bytes = nc::byte_summary(nc::Bits::b225, 256U).w2_bytes;
    const auto path = std::filesystem::temp_directory_path() / "nemo_rotlut_split_header.bin";
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&split), sizeof(split));
    }
    std::ifstream in(path, std::ios::binary);
    bool rejected = false;
    try {
        (void)nc::read_layer_header(in);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "single-codec reader refuses split layer");
    in.seekg(0);
    check(nc::read_layer_header(in, true).flags == 225, "split reader recovers W2 width");
    in.close();
    std::filesystem::remove(path);

    auto bad_magic = h;
    bad_magic.magic[0] = 'X';
    check(!nc::validate_header(bad_magic), "rejects bad magic");

    auto bad_bits = h;
    bad_bits.bits = 400U;
    check(!nc::validate_header(bad_bits), "rejects bad bits");

    auto bad_size = h;
    bad_size.w1_bytes += 64U;
    check(!nc::validate_header(bad_size), "rejects mismatched w1_bytes");

    auto bad_dim = h;
    bad_dim.hidden += 32U;
    check(!nc::validate_header(bad_dim), "rejects hidden not divisible by 64");
}

// Create a small synthetic planar MXFP4+E8M0 2-matrix MoE blob (zero dependency on 422B weights).
std::vector<std::uint8_t> make_synthetic_planar_layer(std::uint32_t experts,
                                                      std::uint32_t hidden,
                                                      std::uint32_t latent,
                                                      unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<unsigned> nibble(0U, 15U);
    std::uniform_int_distribution<unsigned> scale_dist(120U, 126U);  // E8M0 ~ [2^-7, 2^-1]
    const std::size_t w1_bytes = static_cast<std::size_t>(nc::planar_mxfp4_matrix_bytes(hidden, latent));
    const std::size_t w2_bytes = static_cast<std::size_t>(nc::planar_mxfp4_matrix_bytes(latent, hidden));
    const std::size_t stride = w1_bytes + w2_bytes;
    std::vector<std::uint8_t> blob(std::size_t{experts} * stride);
    auto fill_mat = [&](std::uint8_t* dst, std::uint32_t r, std::uint32_t c) {
        const std::size_t cb = std::size_t{r} * (c / 2U);
        const std::size_t sb = std::size_t{r} * (c / 32U);
        for (std::size_t i = 0; i < cb; ++i) dst[i] = static_cast<std::uint8_t>(nibble(rng) | (nibble(rng) << 4U));
        for (std::size_t i = 0; i < sb; ++i) dst[cb + i] = static_cast<std::uint8_t>(scale_dist(rng));
    };
    for (std::uint32_t e = 0; e < experts; ++e) {
        fill_mat(blob.data() + std::size_t{e} * stride, hidden, latent);
        fill_mat(blob.data() + std::size_t{e} * stride + w1_bytes, latent, hidden);
    }
    return blob;
}

template <class Codec>
void test_roundtrip_for_codec(nc::Bits bits,
                              std::span<const std::uint8_t> planar,
                              std::uint32_t experts,
                              std::uint32_t hidden,
                              std::uint32_t latent,
                              std::span<const float> x) {
    const std::string tag = nc::bits_name(bits);
    const auto packed = nc::pack_planar_mxfp4_layer<Codec>(planar, experts, hidden, latent);
    const auto w1_raw = Codec::bytes(packed.w1);
    const auto w2_raw = Codec::bytes(packed.w2);
    check(w1_raw.size() == packed.w1_shape.bytes(), tag + ": packed w1 size");
    check(w2_raw.size() == packed.w2_shape.bytes(), tag + ": packed w2 size");

    // Round-trip through LayerFileHeader on disk.
    const auto tmp = std::filesystem::temp_directory_path() / ("nemochonk_rotlut_test_" + tag + ".bin");
    nc::write_layer_file(tmp.string(), bits, 0U, experts, hidden, latent, w1_raw, w2_raw);
    std::ifstream in(tmp, std::ios::binary);
    const auto hdr = nc::read_layer_header(in);
    std::vector<std::uint8_t> w1_disk(hdr.w1_bytes), w2_disk(hdr.w2_bytes);
    in.read(reinterpret_cast<char*>(w1_disk.data()), static_cast<std::streamsize>(w1_disk.size()));
    in.read(reinterpret_cast<char*>(w2_disk.data()), static_cast<std::streamsize>(w2_disk.size()));
    in.close();
    std::filesystem::remove(tmp);

    check(hdr.bits == static_cast<std::uint16_t>(bits), tag + ": disk header bits");
    check(w1_disk.size() == w1_raw.size() && std::equal(w1_disk.begin(), w1_disk.end(), w1_raw.begin()),
          tag + ": w1 bytes round-trip");
    check(w2_disk.size() == w2_raw.size() && std::equal(w2_disk.begin(), w2_disk.end(), w2_raw.begin()),
          tag + ": w2 bytes round-trip");

    // Run routed integer-evaluation reference over EP slice [1, 3] (tests EP filtering too).
    const auto w1_view = Codec::View::open(w1_disk);
    const auto w2_view = Codec::View::open(w2_disk);
    const std::array<std::uint32_t, 3> ids{0U, 2U, 3U};
    const std::array<float, 3> wts{0.3F, 0.5F, 0.2F};
    std::vector<float> y_full(latent), y_slice(latent);
    nc::routed_moe_a8_reference<Codec>(w1_view, w2_view, x, ids, wts, 0U, experts, nc::kClamp, nc::kRoutedScale, y_full);
    nc::routed_moe_a8_reference<Codec>(w1_view, w2_view, x, ids, wts, 1U, 2U, nc::kClamp, nc::kRoutedScale, y_slice);
    bool finite = true;
    float norm_full = 0.0F, norm_slice = 0.0F;
    for (std::uint32_t i = 0; i < latent; ++i) {
        finite = finite && std::isfinite(y_full[i]) && std::isfinite(y_slice[i]);
        norm_full += y_full[i] * y_full[i];
        norm_slice += y_slice[i] * y_slice[i];
    }
    check(finite, tag + ": routed outputs finite");
    check(norm_full > 0.0F && norm_slice > 0.0F, tag + ": routed outputs non-zero");
}

}  // namespace

int main() {
    test_bits_and_budget();
    test_shapes_for_codec<nc::Codec225>(nc::Bits::b225);
    test_shapes_for_codec<nc::Codec275>(nc::Bits::b275);
    test_shapes_for_codec<nc::Codec325>(nc::Bits::b325);
    test_apply_sq_clamp();
    test_layer_filter();
    test_header_validation();

    constexpr std::uint32_t kTestExperts = 4U;
    constexpr std::uint32_t kTestHidden = 128U;
    constexpr std::uint32_t kTestLatent = 64U;
    const auto planar = make_synthetic_planar_layer(kTestExperts, kTestHidden, kTestLatent, 42U);
    std::mt19937 rng(99U);
    std::normal_distribution<float> dist(0.0F, 0.25F);
    std::vector<float> x(kTestLatent);
    for (float& v : x) v = dist(rng);

    test_roundtrip_for_codec<nc::Codec225>(nc::Bits::b225, planar, kTestExperts, kTestHidden, kTestLatent, x);
    test_roundtrip_for_codec<nc::Codec275>(nc::Bits::b275, planar, kTestExperts, kTestHidden, kTestLatent, x);
    test_roundtrip_for_codec<nc::Codec325>(nc::Bits::b325, planar, kTestExperts, kTestHidden, kTestLatent, x);

    std::printf("nemochonk_rot_lut_tests: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
