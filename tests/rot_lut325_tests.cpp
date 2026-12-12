#include "strix/core/rot_lut325.hpp"
#include "strix/core/rot_lut325_launch.hpp"

#include "core/iu4r.hpp"
#include "strix/ggml_dequant.hpp"
#include "strix/weight/host_rot_lut_calib.hpp"
#include "strix/weight/registry.hpp"
#include "strix/weight/source.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace rl = strix::core::rot_lut325;
namespace g32 = strix::weight::rot_lut;
using Floats = std::vector<float>;
using Block = std::array<float, rl::kGroup>;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <class Exception = std::invalid_argument, class F>
void refuses(F&& f, const char* message) {
    try {
        f();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

void butterflies() {
    // All columns of the explicit Sylvester matrix. These tests are dyadic
    // and exact, including the full Gram matrix and the signed inverse.
    std::array<Block, 64> basis{};
    for (unsigned i = 0; i < 64; ++i) {
        Block unit{};
        unit[i] = 1;
        auto& b = basis[i];
        b = unit;
        rl::fwht64(b);
        for (unsigned j = 0; j < 64; ++j)
            check(b[j] == ((std::popcount(i & j) & 1) ? -0.125F : 0.125F), "Sylvester column");
        auto copy = b;
        rl::fwht64(copy);
        check(copy == unit, "H64 involution");
        rl::rotate(copy);
        rl::inverse(copy);
        check(copy == unit, "signed inverse");
    }
    for (unsigned i = 0; i < 64; ++i)
        for (unsigned j = 0; j < 64; ++j) {
            float dot = 0;
            for (unsigned k = 0; k < 64; ++k) dot += basis[i][k] * basis[j][k];
            check(dot == (i == j ? 1 : 0), "Gram matrix");
        }
}

void codec() {
    constexpr rl::Shape one{32, 64};
    static_assert(one.bytes() == 832 && one.weights() == 2048);
    static_assert(rl::Shape{1, 2048}.bytes() == 832 && rl::Shape{4, 512}.bytes() == 832);
    static_assert(!rl::Shape{31, 64}.bytes() && !rl::Shape{32, 65}.bytes());
    static_assert(!rl::Shape{0, 64}.bytes() && !rl::Shape{1, 2048, 0}.bytes());
    static_assert(!rl::Shape{UINT32_MAX, 0xfffff800U, UINT32_MAX}.bytes());
    Floats source(one.weights());
    auto image = rl::pack(one, source);
    check(reinterpret_cast<std::uintptr_t>(image.data()) % 64 == 0, "alignment");
    auto data = rl::bytes(image);
    check(data.size() == one.bytes(), "tile size");
    check(std::all_of(data.begin(), data.begin() + 768, [](auto b) { return b == 0; }), "zero payload");
    // Literal nibbles of the LE magic, rows, columns and expert count.
    constexpr unsigned header[32]{2,5,2,3,5,3,1,0, 0,2,0,0,0,0,0,0, 0,4,0,0,0,0,0,0, 1};
    for (unsigned l = 0; l < 32; ++l)
        check(data[768 + 2*l] == header[l] && data[769 + 2*l] == 0, "wire header");
    std::vector<std::uint8_t> unaligned(1, 0);
    unaligned.insert(unaligned.end(), data.begin(), data.end());
    const auto view = rl::View::open(std::span(unaligned).subspan(1));
    check(view.shape() == one, "self-description");
    Floats decoded(one.weights(), 1);
    view.unpack(decoded);
    check(source == decoded, "exact zero");
    refuses([&] { (void)rl::pack(one, std::span(source).subspan(1)); }, "short source");
    refuses([&] { (void)rl::View::open(data.first(831)); }, "truncated tile");
    refuses([&] { (void)rl::View::open(unaligned); }, "trailing byte");
    refuses([&] { view.unpack(std::span(decoded).subspan(1)); }, "short output");
    refuses<std::out_of_range>([&] { (void)view.group(0, 32, 0); }, "bad row");
    for (unsigned p : {768U, 784U, 800U, 816U, 831U}) {
        image[0].bytes[p] ^= 0xffU;
        refuses([&] { (void)rl::View::open(data); }, "bad tag or scale");
        image[0].bytes[p] ^= 0xffU;
    }
    Block bad{};
    for (float v : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        bad[0] = v;
        refuses([&] { (void)rl::quantize(bad); }, "nonfinite group");
    }
    bad.fill(1.0e9F);
    refuses<std::overflow_error>([&] { (void)rl::quantize(bad); }, "scale overflow");
    for (unsigned j = 0; j < 64; ++j) {
        Block spike{}, result{};
        spike[j] = 1.5F;
        rl::dequantize(rl::quantize(spike), result);
        check(spike == result, "spike in diagonal subgrid");
    }
    // A group containing arbitrary codes tests the high two bits in every
    // byte and both coordinates of all 64 reachable vector values.
    for (unsigned offset : {0U, 32U}) {
        rl::Group group{};
        group.scale = 0x3c00U;
        Block expected{}, actual{};
        for (unsigned p = 0; p < 8; ++p)
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned code = offset + 4 * p + j;
                expected[8 * p + j] = rl::kX[code & 15U] / 64.F;
                expected[8 * p + j + 4] = rl::kY[code >> 2U] / 64.F;
                for (unsigned bit = 0; bit < 6; ++bit) {
                    const unsigned word = 3 * (p / 4) + (p % 4 == 3 ? bit / 2 : p % 4);
                    const unsigned pos = 8 * j + (p % 4 == 3 ? 6 + bit % 2 : bit);
                    group.words[word] |= ((code >> bit) & 1U) << pos;
                }
            }
        rl::unpack_rotated(group, actual);
        check(actual == expected, "pair stream");
        group.scale = 1;
        refuses([&] { rl::unpack_rotated(group, actual); }, "reserved scale bits");
    }
}

Floats samples(std::size_t n, unsigned seed, bool heavy) {
    std::mt19937 rng(seed);
    const auto uniform = [&] { return (static_cast<double>(rng()) + 0.5) * 0x1p-32; };
    Floats x(n);
    for (auto& v : x) {
        const double z = std::sqrt(-2 * std::log(uniform())) * std::cos(6.283185307179586 * uniform());
        v = static_cast<float>(z * (heavy && uniform() < 0.01 ? 0.32 : 0.02));
    }
    return x;
}

struct Metrics { double mse, sqnr, cosine; };

Metrics score(std::string_view kind, const char* format, double bpw, const Floats& x, const Floats& q) {
    double signal = 0, error = 0, dot = 0, norm = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double a = x[i], b = q[i];
        signal += a*a;
        error += (a-b)*(a-b);
        dot += a*b;
        norm += b*b;
    }
    const Metrics m{error / static_cast<double>(x.size()), 10 * std::log10(signal / error), dot / std::sqrt(signal * norm)};
    std::printf("%s %-16s bpw=%.8f MSE=%.9g SQNR=%.5f dB cosine=%.8f\n",
                kind.data(), format, bpw, m.mse, m.sqnr, m.cosine);
    return m;
}

constexpr rl::Shape quality_shape{32, 2048};
Floats fixture(bool heavy) { return samples(quality_shape.weights(), heavy ? 901U : 319U, heavy); }

void quality(std::ifstream* q4k) {
    constexpr auto s = quality_shape;
    for (bool heavy : {false, true}) {
        const auto* kind = heavy ? "outliers" : "gaussian";
        auto x = fixture(heavy);
        Floats q(x.size());
        const auto image = rl::pack(s, x);
        const auto data = rl::bytes(image);
        const auto repeat = rl::pack(s, x);
        check(std::ranges::equal(data, rl::bytes(repeat)), "nondeterministic pack");
        check(data.size() * 32 == x.size() * 13, "3.25 bpw including metadata");
        rl::View::open(data).unpack(q);
        const auto m = score(kind, "rot-lut325", rl::kBitsPerWeight, x, q);
        check(m.mse < (heavy ? 0.00005 : 0.000014) && m.sqnr > 14.8 && m.cosine > 0.983, "H64 quality floor");

        auto w = x;
        strix::core::iu4r::rotate_rows(w.data(), s.rows, s.columns);
        const auto header = g32::calib::fit_table<4>(w.data(), s.rows, s.columns);
        const auto ref = g32::calib::quantise<4>(w.data(), s.rows, s.columns, header);
        for (unsigned r = 0; r < s.rows; ++r) ref.dequantise_row(r, q.data() + r * s.columns);
        strix::core::iu4r::unrotate_rows(q.data(), s.rows, s.columns);
        const auto g = score(kind, "rot-lut4-g32", g32::Lut4Storage::bits_per_weight(s.columns), x, q);
        check(g.sqnr > 18 && m.sqnr > g.sqnr - 8, "G32 comparison");
        if (q4k) {
            constexpr auto type = static_cast<std::uint32_t>(strix::ggml_dequant::Type::q4_k);
            std::vector<std::byte> packed(strix::ggml_dequant::row_bytes(type, s.weights()));
            check(bool(q4k->read(reinterpret_cast<char*>(packed.data()), static_cast<std::streamsize>(packed.size()))),
                  "short Q4_K fixture");
            strix::ggml_dequant::dequantize_row(type, packed, q);
            check(packed.size() * 16 == x.size() * 9, "Q4_K size");
            const auto k = score(kind, "Q4_K", 4.5, x, q);
            check(k.sqnr > 16 && m.sqnr > k.sqnr - 9, "Q4_K comparison");
        }
    }
    if (q4k) check(q4k->peek() == std::ifstream::traits_type::eof(), "long Q4_K fixture");
}

void dense() {
    for (unsigned l : {1U, 2U, 4U, 8U, 16U, 32U}) {
        const rl::Shape s{32 / l, 64 * l * 3, 2};
        const auto source = samples(s.weights(), l, true);
        auto image = rl::pack(s, source);
        const auto view = rl::View::open(rl::bytes(image));
        Floats w(s.weights());
        view.unpack(w);
        for (unsigned r : {1U, 4U, 8U, 16U}) {
            const auto x = samples(r * s.columns, 113, false);
            Floats out(r * s.rows), one(s.rows);
            rl::gemv(view, x, r, out, 1);
            for (unsigned i = 0; i < r; ++i) {
                rl::gemv(view, std::span(x).subspan(i * s.columns, s.columns), 1, one, 1);
                for (unsigned n = 0; n < s.rows; ++n) {
                    double dot = 0, mag = 0;
                    for (unsigned k = 0; k < s.columns; ++k) {
                        const double v = static_cast<double>(x[i * s.columns + k]) * w[(s.rows + n) * s.columns + k];
                        dot += v;
                        mag += std::abs(v);
                    }
                    check(out[i*s.rows + n] == one[n], "verify vs decode");
                    check(std::abs(one[n] - dot) <= 2e-6 * mag + 1e-10, "GEMV vs unpacked weights");
                }
            }
        }
        refuses([&] { rl::gemv(view, {}, 0, {}); }, "empty GEMV");
        refuses([&] { rl::gemv(view, {}, 17, {}); }, "wide GEMV");
        image.back().bytes[768] ^= 1U;
        refuses([&] { (void)rl::View::open(rl::bytes(image)); }, "inconsistent final tile");
    }
}

void registry() {
    namespace wt = strix::weight;
    constexpr rl::Shape shape{16, 512, 3};
    const auto* fmt = wt::find_format(wt::builtin_registry(), wt::kRotLut325WeightStorage);
    check(fmt && fmt->semantic_decode_supported, "unregistered H64");
    auto image = rl::pack(shape, samples(shape.weights(), 72, false));
    wt::WeightView w{};
    w.storage = fmt->id;
    w.shape = {{shape.experts, shape.rows, shape.columns, 0}, 3};
    w.payload = {wt::memory_source(std::as_bytes(rl::bytes(image))), {0, shape.bytes()}};
    check(bool(fmt->geometry(w.parameters, w.geometry)) && !w.geometry.row_addressable &&
          w.geometry.payload_alignment == 64 && bool(wt::validate_weight(w)), "registry geometry");
    const auto cost = fmt->cost(w, {});
    check(cost.packed_bytes_per_weight.numerator == 13 && cost.packed_bytes_per_weight.denominator == 32,
          "registry byte cost");
    Floats reference(shape.weights()), actual(89);
    rl::View::open(rl::bytes(image)).unpack(reference);
    wt::DecodeBuffer out{std::as_writable_bytes(std::span(actual)), 0};
    const wt::DecodeRequest slice{8190, actual.size(), {}, wt::Scalar::f32};
    check(bool(wt::decode_reference(wt::builtin_registry(), w, slice, out)) && out.written == out.bytes.size() &&
          std::equal(actual.begin(), actual.end(), reference.begin()+8190), "reference slice across experts");
    w.shape = {{shape.rows * shape.experts, shape.columns, 0, 0}, 2};
    check(!wt::validate_weight(w), "shape metadata bypass");
    w.shape = {{shape.experts, shape.rows, shape.columns, 0}, 3};
    image.back().bytes[831] = 0xffU;
    w.payload.source = wt::memory_source(std::as_bytes(rl::bytes(image)));
    check(!wt::decode_reference(wt::builtin_registry(), w, slice, out) && out.written == 0, "malformed bank");
}

void routed() {
    constexpr rl::Shape shape{12, 512, 5};
    constexpr unsigned top = 3;
    static_assert(!rl::plan(shape, 1));
    static_assert(!rl::plan(shape, 17, top));
    static_assert(!rl::plan(shape, 1, shape.experts + 1));
    static_assert(!rl::plan({1, 2048, 65536}, 16, 4096));
    const auto image = rl::pack(shape, samples(shape.weights(), 965, true));
    const auto bank = rl::View::open(rl::bytes(image));
    for (unsigned r : {1U, 4U, 8U, 16U}) {
        std::vector<std::uint32_t> ids(r * top);
        Floats weights(ids.size());
        for (unsigned i = 0; i < ids.size(); ++i) {
            ids[i] = (i / top + (i % top == 2 ? 3U : 0U)) % shape.experts;  // repeated expert
            weights[i] = i % top == 0 ? 0.F : i % top == 1 ? 0.3F : 0.7F;
        }
        for (bool slots : {false, true}) {
            const rl::Routes routes{ids, weights, slots};
            const auto p = rl::plan(shape, r, routes);
            check(p && p.top_k == top && p.input_rows == (slots ? r * top : r) &&
                  p.scratch_floats == p.x_floats + ids.size() * shape.rows, "route plan");
            auto x = samples(p.x_floats, r, false);
            Floats out(p.output_floats), raw(ids.size() * shape.rows);
            rl::moe(bank, x, r, routes, out);
            rl::moe(bank, x, r, {ids, {}, slots}, raw);
            Floats reference(out.size()), single(shape.rows);
            for (unsigned i = 0; i < ids.size(); ++i) {
                const auto input = std::span(x).subspan((slots ? i : i/top) * shape.columns, shape.columns);
                rl::gemv(bank, input, 1, single, ids[i]);
                for (unsigned n = 0; n < shape.rows; ++n) {
                    check(raw[i * shape.rows + n] == single[n], "expert gather");
                    float& sum = reference[(i / top) * shape.rows + n];
                    sum = std::fma(weights[i], single[n], sum);
                }
            }
            check(reference == out, "expert ordered combination");
            Floats scratch(p.scratch_floats + 4);
            const auto offset = (4 - (reinterpret_cast<std::uintptr_t>(scratch.data()) / sizeof(float)) % 4) % 4;
            rl::Launch args{shape, r, bank.bytes(), x, out, std::span(scratch).subspan(offset, p.scratch_floats), routes};
            check(bool(args.checked_plan()), "valid launch refused");
            auto bad = args;
            bad.scratch = args.scratch.subspan(1);
            check(!bad.checked_plan(), "undersized workspace");
            bad = args;
            bad.output = args.scratch.first(out.size());
            check(!bad.checked_plan(), "workspace alias");
            bad = args;
            bad.routes.coefficients = std::span(weights).subspan(1);
            check(!bad.checked_plan(), "missing routing weight");
            const auto saved = ids.back();
            ids.back() = shape.experts;
            refuses<std::out_of_range>([&] { rl::moe(bank, x, r, routes, out); }, "invalid expert");
            check(out == reference, "bad route partially committed");
            ids.back() = saved;
        }
    }
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc == 3 && std::string_view(argv[1]) == "--samples") {
        std::ofstream out(argv[2], std::ios::binary);
        for (bool heavy : {false, true}) {
            const auto x = fixture(heavy);
            out.write(reinterpret_cast<const char*>(x.data()), static_cast<std::streamsize>(x.size() * sizeof(float)));
        }
        out.close();
        check(bool(out), "write sample matrices");
    } else if (argc == 3 && std::string_view(argv[1]) == "--q4k") {
        std::ifstream in(argv[2], std::ios::binary);
        quality(&in);
    } else {
        check(argc == 1, "unexpected arguments");
        butterflies();
        codec();
        registry();
        dense();
        routed();
        quality(nullptr);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "rot-lut325: %s\n", e.what());
    return 1;
}
