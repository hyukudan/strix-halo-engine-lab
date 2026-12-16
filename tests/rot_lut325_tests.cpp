#include "strix/core/rot_lut325.hpp"
#include "strix/core/rot_lut325_launch.hpp"

#include "core/iu4r.hpp"
#include "strix/ggml_dequant.hpp"
#include "strix/weight/host_rot_lut_calib.hpp"
#include "strix/weight/dual_resident.hpp"
#include "strix/weight/registry.hpp"
#include "strix/weight/source.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace rl = strix::core::rot_lut325;
static_assert(rl::prefer_m16(512U * 6U, 384U));
static_assert(!rl::prefer_m16(1024U * 6U, 384U));
static_assert(!rl::prefer_m16(4096U * 6U, 384U));
static_assert(rl::prefer_m16(15U, 1U));
static_assert(rl::prefer_m16(511U * 6U, 192U));
static_assert(!rl::prefer_m16(512U * 6U, 192U));
constexpr rl::PairList below_ep{nullptr, nullptr, nullptr, nullptr, 1U, 1023U * 6U, false, nullptr, 384U};
static_assert(rl::prefer_m16(below_ep.expected_pairs(192U), 192U));
constexpr rl::PairList ep_pairs{nullptr, nullptr, nullptr, nullptr, 1U, 1025U * 6U, false, nullptr, 384U};
static_assert(ep_pairs.expected_pairs(192U) == 3075U);
static_assert(!rl::split_candidate(true, ep_pairs.expected_pairs(192U), 192U, 4U, false));
static_assert(ep_pairs.expected_pairs(384U) == ep_pairs.pairs);
static_assert(!rl::split_candidate(true, 32U * 384U, 384U, 4U, false));
static_assert(rl::split_candidate(true, 33U * 384U, 384U, 4U, false));
static_assert(!rl::split_candidate(false, 64U, 1U, 4U, false));
static_assert(!rl::split_candidate(true, 64U, 1U, 2U, true));
static_assert(!rl::split_candidate(true, 64U, 1U, 32U, false));
static_assert(!rl::split_candidate(true, UINT32_MAX, UINT32_MAX, 4U, false));
static_assert(rl::prefill_window_rows(257U, 512U) == 257U && rl::prefill_window_rows(513U, 512U) == 512U);
static_assert(rl::prefill_window_rows(2048U, 1024U) == 1024U && rl::prefill_window_rows(4096U, 999U) == 256U);
static_assert(rl::prefill_window_rows(4096U, 2048U) == 2048U && rl::prefill_window_rows(8192U, 4096U) == 4096U);
static_assert(rl::prefill_window_rows(0U) == 0U && rl::prefill_window_rows(15U) == 15U);
static_assert(rl::prefill_window_rows(256U) == 256U && rl::prefill_window_rows(4096U) == 256U);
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

void dual_resident() {
    namespace wt = strix::weight;
    using strix::exec::Phase;
    using wt::Error;
    constexpr rl::Shape shape{1, 2048};
    const auto image = rl::pack(shape, Floats(shape.weights()));
    const auto source = std::as_bytes(rl::bytes(image));
    const auto checkpoint = wt::digest_bytes(source);
    const wt::Shape logical{{1, 2048, 0, 0}, 2};
    const wt::TensorBinding binding{42, wt::Role::dense_up, logical, UINT32_MAX,
        {wt::kRotLut325WeightStorage, wt::kQ8WeightStorage, {"plain.f16", 1}, {"nvidia.nvfp4", 1}}, 0};
    const auto entry = [&](wt::Id storage, std::span<const wt::Byte> payload) {
        wt::WeightMapEntry e{binding, {}};
        e.weight.tensor = binding.tensor;
        e.weight.storage = storage;
        e.weight.shape = logical;
        e.weight.payload = {wt::memory_source(payload), {0, payload.size()}};
        check(bool(wt::format_geometry(storage, {}, e.weight.geometry)), "dual geometry");
        return e;
    };
    auto decode = entry(wt::kRotLut325WeightStorage, source);
    auto prefill = entry(wt::kQ8WeightStorage, std::vector<wt::Byte>(64 * 34));
    const auto native = [](const wt::WeightMapEntry& e, unsigned kernel) {
        wt::Plan p{};
        p.selected.kernel = kernel;
        p.selected.storage = e.weight.storage;
        p.selected.image = e.weight.storage;
        p.selected.arithmetic = {"test.f32", 1};
        p.selected.backend = wt::Backend::cpu;
        p.selected.strategy = wt::Strategy::native;
        p.selected.exactness = wt::Exactness::fast;
        p.selected.resources.image_bytes = e.weight.payload.range.bytes;
        p.selected.resources.workspace_bytes = p.workspace_bytes = 16;
        return p;
    };
    auto compact = native(decode, 1);
    auto wide = native(prefill, 2);
    wt::ResidentSpec a{decode, compact, checkpoint, "decode-v1"};
    wt::ResidentSpec b{prefill, wide, checkpoint, "prefill-v1"};
    wt::Hardware hw{};
    hw.backend = wt::Backend::cpu;
    hw.arch = "fixture";
    auto context = wt::cpu_execution_context();
    wt::ImageCache cache(65536);
    wt::DualResident pair;
    wt::DualResidentPolicy policy{};
    const auto bind = [&] { return pair.bind(policy, a, b, hw, context, cache); };
    check(bool(bind()) && !pair.receipt() && !pair.select(Phase::decode, 1, context) &&
          !cache.bytes_reserved(), "dual default changed incumbent");
    policy.enabled = true;
    check(bind().code == Error::unsupported_shape, "missing threshold");
    policy.prefill_min_rows = 8;
    check(bind().code == Error::unqualified, "missing fidelity tag");
    policy.fidelity_tag = "synthetic-gate-not-run";
    policy.reserve_bytes = 512;
    const auto bytes = source.size() + prefill.weight.payload.range.bytes;
    hw.free_bytes = bytes + 32 + policy.reserve_bytes;
    hw.cache_budget_bytes = bytes + 32;
    --hw.free_bytes;
    check(bind().code == Error::memory_budget, "reserve ignored");
    ++hw.free_bytes;
    --hw.cache_budget_bytes;
    check(bind().code == Error::memory_budget, "workspace ignored");
    ++hw.cache_budget_bytes;
    wide.workspace_bytes = UINT64_MAX;
    check(bind().code == Error::memory_budget, "workspace overflow");
    wide.workspace_bytes = 16;
    b.checkpoint = {};
    check(bind().code == Error::stale_source, "missing checkpoint");
    b.checkpoint = checkpoint;
    b.checkpoint.bytes[0] ^= 1U;
    check(bind().code == Error::stale_source, "different checkpoint");
    b.checkpoint = checkpoint;
    prefill.binding.role = wt::Role::dense_down;
    check(bind().code == Error::malformed, "different role");
    prefill.binding = binding;
    prefill.weight.shape.dims[1] = 4096;
    check(bind().code == Error::unsupported_shape, "different shape");
    prefill.weight.shape = logical;
    wide.selected.backend = wt::Backend::cuda;
    check(bind().code == Error::unsupported_backend, "different device backend");
    wide.selected.backend = hw.backend;
    wide.selected.required_isa = 1;
    check(bind().code == Error::unavailable_isa, "missing ISA");
    wide.selected.required_isa = 0;
    check(!pair.receipt() && !cache.bytes_reserved(), "refusal allocated an image");

    check(bool(bind()), "dual exact budget");
    const auto* receipt = pair.receipt();
    check(receipt && receipt->image_bytes == bytes && receipt->workspace_bytes == 32 &&
          receipt->policy.fidelity_tag == policy.fidelity_tag && receipt->policy.fidelity_receipt == wt::Digest256{} &&
          receipt->decode.key.storage == wt::kRotLut325WeightStorage && receipt->prefill.key.storage == wt::kQ8WeightStorage &&
          receipt->decode.data != receipt->prefill.data && cache.bytes_reserved() == bytes, "dual receipt");
    const auto* packed = static_cast<const std::uint8_t*>(receipt->decode.data);
    check(std::equal(rl::bytes(image).begin(), rl::bytes(image).end(), packed), "resident bytes differ");
    for (auto phase : {Phase::decode, Phase::verify, Phase::draft})
        for (auto r : {1U, 4U, 8U, 16U})
            check(pair.select(phase, r, context) == &receipt->decode, "compact path changed");
    check(pair.select(Phase::prefill, 7, context) == &receipt->decode &&
          pair.select(Phase::prefill, 8, context) == &receipt->prefill &&
          pair.select(Phase::prefill, 4096, context) == &receipt->prefill &&
          !pair.select(Phase::prefill, 0, context) && !pair.select(Phase::restore, 1, context), "prefill threshold");
    auto other = context;
    other.stream = &other;
    check(!pair.select(Phase::decode, 1, other), "different stream");
    check(!cache.evict_completed(UINT64_MAX), "active lease evicted");
    policy.enabled = false;
    check(bool(bind()) && !pair.receipt() && cache.evict_completed(UINT64_MAX) == bytes, "off did not release leases");
    policy.enabled = true;
    wt::ImageCache short_cache(source.size() + 16);
    check(pair.bind(policy, a, b, hw, context, short_cache).code == Error::memory_budget &&
          !pair.receipt() && short_cache.evict_completed(UINT64_MAX) == source.size(), "partial pin on failure");

    prefill = entry({"plain.f16", 1}, std::vector<wt::Byte>(4096));
    wide = native(prefill, 3);
    hw.free_bytes = hw.cache_budget_bytes = 65536;
    check(bool(bind()) && pair.select(Phase::prefill, 8, context)->kernel == 3, "FP16 prefill");
    prefill = entry({"nvidia.nvfp4", 1}, std::vector<wt::Byte>(1024));
    const std::vector<wt::Byte> scales(128, wt::Byte{0x38});
    const std::array<wt::Byte, 4> one{wt::Byte{}, wt::Byte{}, wt::Byte{0x80}, wt::Byte{0x3f}};
    prefill.weight.sidecars = {
        {"block_scales", wt::Scalar::e4m3fn, {{1,128,0,0},2}, {wt::memory_source(scales), {0,128}}},
        {"tensor_scale", wt::Scalar::f32, {{1,0,0,0},1}, {wt::memory_source(one), {0,4}}}};
    wide = native(prefill, 4);
    hw.cache_budget_bytes = source.size() + 1024 + 128 + 4 + 32;
    --hw.cache_budget_bytes;
    check(bind().code == Error::memory_budget && !pair.receipt(), "sidecars omitted from budget");
    ++hw.cache_budget_bytes;
    check(bool(bind()), "NVFP4 pin");
    const auto& parts = pair.receipt()->prefill.sidecars;
    check(parts.size() == 2 && parts[0].bytes == scales.size() && parts[1].bytes == one.size() &&
          std::equal(scales.begin(), scales.end(), static_cast<const wt::Byte*>(parts[0].data)) &&
          std::equal(one.begin(), one.end(), static_cast<const wt::Byte*>(parts[1].data)), "scale images");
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
// The integer evaluation: host staging, the level table and the window copy.
void integer() {
    check(rl::kIntegerIdentity != rl::kIdentity, "integer evaluation shares the FP32 identity");
    for (unsigned l : {1U, 2U, 4U, 8U, 16U, 32U}) {
        const rl::Shape s{(32 / l) * 2, 64 * l * 3, 3};
        const auto source = samples(s.weights(), 40 + l, true);
        const auto image = rl::pack(s, source);
        const auto view = rl::View::open(rl::bytes(image));
        Floats w(s.weights());
        view.unpack(w);
        const unsigned r = 5, groups = s.columns / rl::kGroup;
        auto x = samples(r * s.columns, 77 + l, false);
        std::fill_n(x.begin() + s.columns, rl::kGroup, 0.F);  // an all-zero group
        std::vector<std::int8_t> codes(x.size());
        Floats steps(r * groups), out(r * s.rows), exact(r * s.rows), one(s.rows);
        rl::stage_a8(x, s.columns, codes, steps);
        check(steps[groups] == 0.F, "zero group step");
        for (unsigned k = 0; k < rl::kGroup; ++k) check(codes[s.columns + k] == 0, "zero group code");
        for (unsigned g = 0; g < r * groups; ++g) {
            int peak = 0;
            for (unsigned k = 0; k < rl::kGroup; ++k) peak = std::max(peak, std::abs(int{codes[g * rl::kGroup + k]}));
            check(g == groups ? peak == 0 : peak == 127, "group peak code");
            check(steps[g] >= 0.F && std::isfinite(steps[g]), "group step");
        }
        for (unsigned e = 0; e < s.experts; ++e) {
            rl::gemv_a8(view, codes, steps, r, out, e);
            for (unsigned i = 0; i < r; ++i) {
                const auto row = std::span(x).subspan(i * s.columns, s.columns);
                rl::gemv(view, row, 1, std::span(exact).subspan(i * s.rows, s.rows), e);
                rl::gemv_a8(view, std::span(codes).subspan(i * s.columns, s.columns),
                            std::span(steps).subspan(i * groups, groups), 1, one, e);
                for (unsigned n = 0; n < s.rows; ++n) {
                    double mag = 0;
                    for (unsigned k = 0; k < s.columns; ++k)
                        mag += std::abs(double{w[(std::size_t{e} * s.rows + n) * s.columns + k]});
                    double peak = 0;
                    for (float v : row) peak = std::max(peak, std::abs(double{v}));
                    check(out[i * s.rows + n] == one[n], "integer rows depend on the batch");
                    // Half a step per input, against the largest rotated input (at most 8 peaks).
                    check(std::abs(double{one[n]} - exact[i * s.rows + n]) <= 8 * peak / 254 * mag + 1e-10,
                          "integer evaluation outside its rounding bound");
                }
            }
        }
        // Level bytes are the unpacked weights of a unit scale.
        const auto group = view.group(0, 0, 0);
        std::array<std::int8_t, rl::kGroup> level{};
        rl::levels(group, level);
        bool nonzero = false;
        for (auto v : level) {
            check(v != std::int8_t{-128}, "level range");
            nonzero |= v != 0;
        }
        check(nonzero, "empty level table");

        // One expert, a row band and a group band. Values are those of the source.
        const unsigned p = 32 / l;
        for (unsigned first_group : {0U, l})
            for (unsigned first_row : {0U, p}) {
                const unsigned lanes = std::gcd(l, 32U);
                const rl::Shape bank{p, 64 * l, 1};
                check(bank.lanes() == lanes, "window lane count");
                check(rl::window_fits(s, 2, first_row, p, first_group, l), "valid window refused");
                std::vector<std::uint8_t> bytes(bank.bytes());
                rl::window(view, 2, first_row, p, first_group, l, bank, bytes);
                const auto part = rl::View::open(bytes);
                Floats pw(bank.weights());
                part.unpack(pw);
                for (unsigned n = 0; n < p; ++n)
                    for (unsigned k = 0; k < bank.columns; ++k)
                        check(std::bit_cast<std::uint32_t>(pw[n * bank.columns + k]) ==
                              std::bit_cast<std::uint32_t>(w[(std::size_t{2} * s.rows + first_row + n) * s.columns +
                                                             first_group * rl::kGroup + k]),
                              "window value");
            }
        check(!rl::window_fits(s, 3, 0, p, 0, l), "window past the experts");
        check(!rl::window_fits(s, 0, s.rows, p, 0, l), "window past the rows");
        check(!rl::window_fits(s, 0, 0, p, 3 * l, l), "window past the groups");
        std::vector<std::uint8_t> small(rl::kTileBytes);
        refuses([&] { rl::window(view, 3, 0, p, 0, l, {p, 64 * l, 1}, small); }, "window of a missing expert");
        refuses([&] { rl::gemv_a8(view, codes, steps, 0, out); }, "empty integer GEMV");
        refuses([&] { rl::stage_a8(x, 63, codes, steps); }, "ragged stage");
    }
    // Nonfinite inputs poison their group only.
    Floats x(2 * rl::kGroup, 1.F), steps(2);
    x[3] = std::numeric_limits<float>::infinity();
    std::vector<std::int8_t> codes(x.size());
    rl::stage_a8(x, 2 * rl::kGroup, codes, steps);
    check(std::isnan(steps[0]) && std::isfinite(steps[1]), "nonfinite group step");

    // Tail-bubble-aware burst selection (backend-neutral, runtime CU count).
    check(rl::select_walk_burst(1024U, 2U, 8U, 0U) == 4U, "unknown CU count keeps max burst");
    check(rl::select_walk_burst(2048U, 1U, 8U, 0U) == 8U, "unknown CU count keeps max burst (ksteps=1)");
    check(rl::select_walk_burst(320U, 9U, 6U, 40U) == 1U, "ksteps >= kBurstTiles stays at burst 1");
    // 40-CU device (cap = 320 CTAs/wave): GLM TP2 gate/up (1024 panels, ksteps=2, 8 experts) and down (2048 panels, ksteps=1, 8 experts)
    // trim burst from 4/8 (512 CTAs = 1.6 waves, 20% wave waste) to reduce tail waste below 10%.
    const unsigned b_gu = rl::select_walk_burst(1024U, 2U, 8U, 40U);
    const unsigned b_dn = rl::select_walk_burst(2048U, 1U, 8U, 40U);
    const auto waste_of = [](unsigned panels, unsigned b, unsigned g, unsigned cap) {
        const unsigned ctas = (1U + (panels - 1U) / (rl::kWalkWaves * b)) * g;
        const unsigned waves = (ctas + cap - 1U) / cap;
        return static_cast<double>(waves * cap - ctas) / static_cast<double>(waves * cap);
    };
    check(b_gu >= 1U && b_gu < 4U && waste_of(1024U, b_gu, 8U, 320U) < 0.10, "gate/up burst trims 40-CU tail waste");
    check(b_dn >= 1U && b_dn < 8U && waste_of(2048U, b_dn, 8U, 320U) < 0.10, "down burst trims 40-CU tail waste");
    // Large grid (>= 4 full waves) keeps max burst.
    check(rl::select_walk_burst(2048U, 1U, 64U, 40U) == 8U, "large grid keeps max burst");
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
        constexpr int bound = 64 * 127 * 127;
        for (int dot = -bound; dot <= bound; ++dot) {
            const float decoded = std::bit_cast<float>(rl::kDotBias + dot) - rl::kDotBiasFloat;
            check(std::bit_cast<unsigned>(decoded) == std::bit_cast<unsigned>(static_cast<float>(dot)),
                  "seeded WMMA group conversion");
        }
        butterflies();
        codec();
        registry();
        dense();
        routed();
        integer();
        dual_resident();
        quality(nullptr);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "rot-lut325: %s\n", e.what());
    return 1;
}
