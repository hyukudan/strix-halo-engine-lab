// rot-lut4-g32-v1 / rot-lut6-g32-v1 in the shared low-bit pack container: registration, entry encoding, the coding
// hook (bytes independent of the thread count, a factor shared by the matrices of one input, the cone of a routed
// expert, the calibration identity), the loader's admission rules and the pack identity.
#include "strix/weight/pack_source.hpp"
#include "strix/weight/resolve.hpp"
#include "strix/weight/rot_lut_pack.hpp"
#include "strix/weight/rot_lut_pack_build.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace wei = strix::weight;
namespace rl = strix::weight::rot_lut;

int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
}

// A BF16 source matrix held in memory, as the pack tools see a checkpoint tensor.
struct SourceMatrix {
    std::size_t rows = 0, columns = 0;
    std::vector<std::uint8_t> bf16;
    wei::PackMatrixSource source{};  // value-initialised: the scale plane of a BF16 source must be empty
    wei::Digest256 digest{};
    std::vector<float> values;  // decoded (exact widening)
};

SourceMatrix make_source(std::size_t rows, std::size_t columns, std::uint32_t seed) {
    SourceMatrix m;
    m.rows = rows;
    m.columns = columns;
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 0.05F);
    m.bf16.resize(rows * columns * 2U);
    for (std::size_t i = 0; i < rows * columns; ++i) {
        const float v = dist(rng) * (1.0F + static_cast<float>(i % 7U));
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof bits);
        const auto top = static_cast<std::uint16_t>(bits >> 16U);
        m.bf16[2U * i] = static_cast<std::uint8_t>(top & 0xffU);
        m.bf16[2U * i + 1U] = static_cast<std::uint8_t>(top >> 8U);
    }
    m.source.encoding = wei::PackMatrixSource::Encoding::bf16;
    m.source.rows = rows;
    m.source.columns = columns;
    m.source.codes = {wei::memory_source(std::as_bytes(std::span(m.bf16))), {0, m.bf16.size()}};
    const auto status = m.source.decode(m.values, &m.digest);
    check(static_cast<bool>(status), "source decode");
    wei::Digest256 again{};
    check(static_cast<bool>(m.source.digest(again)) && again == m.digest, "decode digest == source digest");
    return m;
}

// Second moments of `rows` random input rows of width k: full layout, lower triangle filled.
std::vector<double> make_moments(std::size_t k, std::size_t rows, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    std::vector<double> h(k * k, 0.0), x(k);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t j = 0; j < k; ++j) x[j] = dist(rng) * (1.0 + 0.5 * static_cast<double>(j % 5U));
        for (std::size_t i = 0; i < k; ++i)
            for (std::size_t j = 0; j <= i; ++j) h[i * k + j] += x[i] * x[j];
    }
    return h;
}

rl::build::CodedMatrix code(const SourceMatrix& m, unsigned bits, unsigned threads, std::vector<double> moments = {}) {
    std::vector<float> w = m.values;
    rl::build::Recipe recipe;
    recipe.bits = bits;
    recipe.threads = threads;
    return rl::build::code_matrix(w, m.rows, m.columns, std::move(moments), recipe);
}

wei::Digest256 checkpoint_identity() {
    static constexpr std::uint8_t seed[] = {'r', 'o', 't', '-', 'l', 'u', 't'};
    return wei::digest_bytes(std::as_bytes(std::span(seed)));
}

template <class Fn>
bool throws_invalid(const Fn& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

struct Planned {
    std::string name, role;
    const SourceMatrix* source;
    rl::build::CodedMatrix coded;
    wei::Digest256 calibration{};
    std::string coder{};  // empty: the identity label
};

// Publishes a checked pack; `bad` (when not null) receives the error of a refused entry or finish.
bool write_pack(const std::string& path, std::vector<Planned> items, std::string* bad = nullptr) {
    try {
        std::vector<std::string_view> names;
        for (const auto& item : items) names.push_back(item.name);
        wei::LowbitPackWriter writer(checkpoint_identity(), path, names, wei::PackVersion::checked);
        for (auto& item : items) {
            if (item.coder.empty()) {
                rl::build::add_matrix(writer, item.name, item.role, item.source->digest, item.calibration, std::move(item.coded));
            } else {
                writer.add(item.name, rl::storage_of(item.coded.bits), item.coded.rows, item.coded.columns, item.source->digest,
                           std::move(item.coded.entry.payload), std::nullopt, {item.role, item.coder, item.calibration},
                           std::move(item.coded.entry.header));
            }
        }
        const auto status = writer.finish();
        if (!status && bad) *bad = status.detail;
        return static_cast<bool>(status);
    } catch (const std::exception& e) {
        if (bad) *bad = e.what();
        return false;
    }
}

void test_registration() {
    const auto& registry = wei::builtin_registry();
    for (const unsigned bits : {4U, 6U}) {
        const auto id = rl::storage_of(bits);
        check(wei::rot_lut_bits(id) == bits && wei::is_rot_lut_storage(id), "storage bit width");
        const auto* format = wei::find_format(registry, id);
        check(format != nullptr, "storage registered");
        wei::Geometry g{};
        check(format && static_cast<bool>(format->geometry({}, g)) && g.block_elements == 256U &&
                  g.block_bytes == (bits == 4U ? 132U : 196U) && g.group_elements == 32U,
              "registered geometry is one tile");
        check(format && !format->semantic_decode_supported, "no generic decode of a rotated storage");
        std::uint64_t bytes = 0;
        check(static_cast<bool>(wei::rot_lut_payload_bytes(id, 3U, 2048U, bytes)) && bytes == 3U * (8U * (bits == 4U ? 132U : 196U) + 4U),
              "payload bytes: row scales and tiles");
        check(!wei::rot_lut_payload_bytes(id, 3U, 2000U, bytes) && !wei::rot_lut_payload_bytes(id, 0U, 2048U, bytes) &&
                  !wei::rot_lut_payload_bytes(id, 1U, 0U, bytes) && !wei::rot_lut_payload_bytes(id, std::uint64_t{1} << 32U, 256U, bytes),
              "payload bytes refuse a shape outside the format");
    }
    std::uint64_t bytes = 0;
    check(!wei::rot_lut_payload_bytes(wei::kSP4WeightStorage, 1U, 256U, bytes), "payload bytes refuse another storage");
    check(!wei::is_rot_lut_storage(wei::kSP4TWeightStorage) && !wei::is_rot_lut_storage({"strix.rot_lut4_g32", 2}),
          "other storages and revisions are not rot-lut");
    // 4.141 / 6.141 bit per weight at K = 2048, row scale included.
    check(std::fabs(rl::Lut4Storage::bits_per_weight(2048U) - 4.140625) < 1e-12 &&
              std::fabs(rl::Lut6Storage::bits_per_weight(2048U) - 6.140625) < 1e-12,
          "bits per weight");
}

void test_header_rules() {
    rl::Lut4Header h4;
    h4.table = rl::kDefaultLut4Table;
    std::vector<std::uint8_t> bytes(rl::Lut4Storage::header_bytes);
    h4.write(bytes.data());
    check(wei::rot_lut_header_defect(wei::kRotLut4G32WeightStorage, bytes).empty(), "valid lut4 header");
    check(!wei::rot_lut_header_defect(wei::kRotLut6G32WeightStorage, bytes).empty(), "lut4 header on a lut6 storage");
    check(!wei::rot_lut_header_defect(wei::kRotLut4G32WeightStorage, {}).empty(), "missing header");
    check(!wei::rot_lut_header_defect(wei::kQ4G64WeightStorage, bytes).empty() &&
              wei::rot_lut_header_defect(wei::kQ4G64WeightStorage, {}).empty(),
          "another storage carries no rot-lut header");
    const auto mutated = [&](std::size_t at, std::uint8_t value) {
        auto copy = bytes;
        copy[at] = value;
        return !wei::rot_lut_header_defect(wei::kRotLut4G32WeightStorage, copy).empty();
    };
    check(mutated(0, 2U), "unknown version refused");
    check(mutated(1, 6U), "bit width mismatch refused");
    check(mutated(2, 6U), "tier group other than 32 refused");
    check(mutated(3, 1U), "unknown flag refused");
    check(mutated(4, 7U), "tile other than 256 refused");
    check(mutated(6, 1U), "reserved byte refused");
    check(mutated(8, 0U), "zero magnitude refused");
    check(mutated(9, bytes[8]), "table that does not increase refused");
    check(mutated(15, 0x80U), "negative magnitude refused");
    auto longer = bytes;
    longer.push_back(0U);
    check(!wei::rot_lut_header_defect(wei::kRotLut4G32WeightStorage, longer).empty(), "oversized header refused");
    check(!wei::lowbit_header_defect(wei::kRotLut4G32WeightStorage, wei::sp::Header{}).empty() &&
              wei::lowbit_header_defect(wei::kRotLut4G32WeightStorage, std::nullopt).empty(),
          "a rot-lut entry takes no Strix pack header");
}

void test_coding_hook(const SourceMatrix& a, const SourceMatrix& b) {
    for (const unsigned bits : {4U, 6U}) {
        const auto one = code(a, bits, 1U), many = code(a, bits, 5U);
        check(one.entry.payload == many.entry.payload && one.entry.header == many.entry.header, "plain coding: bytes independent of threads");
        check(one.entry.header.size() == (bits == 4U ? 16U : 40U), "entry header size");
        std::uint64_t want = 0;
        check(static_cast<bool>(wei::rot_lut_payload_bytes(rl::storage_of(bits), a.rows, a.columns, want)) &&
                  want == one.entry.payload.size(),
              "entry payload size");
        check(one.relative_weight_error > 0.0 && one.relative_weight_error < (bits == 4U ? 0.05 : 0.004), "plain coding error");
        check(!one.calibrated && std::isnan(one.relative_output_error), "no output error without moments");
    }
    const auto h = make_moments(b.columns, 3U * b.columns, 77U);
    const auto one = code(b, 6U, 1U, h), many = code(b, 6U, 4U, h);
    check(one.entry.payload == many.entry.payload && one.entry.header == many.entry.header, "calibrated coding: bytes independent of threads");
    check(one.calibrated && one.factor_identity_error < rl::calib::kIdentityBound, "inverse factor verified");
    // One factor for every matrix that reads the same input: the bytes of coding each from the moments.
    {
        rl::build::Recipe recipe;
        const auto c = make_source(23U, b.columns, 13U);
        const auto shared = rl::build::make_factor(h, b.columns, recipe.damp, 3U);
        bool same = true;
        for (const unsigned bits : {4U, 6U})
            for (const SourceMatrix* m : {&b, &c}) {
                recipe.bits = bits;
                recipe.threads = bits == 4U ? 1U : 4U;
                std::vector<float> w = m->values;
                const auto from_factor = rl::build::code_matrix(w, m->rows, m->columns, &shared, recipe);
                const auto from_moments = code(*m, bits, 2U, h);
                same = same && from_factor.entry.payload == from_moments.entry.payload && from_factor.entry.header == from_moments.entry.header &&
                       from_factor.calibrated && from_factor.factor_identity_error == from_moments.factor_identity_error &&
                       from_factor.relative_output_error == from_moments.relative_output_error;
            }
        check(same, "shared factor: the bytes and errors of one factor per matrix");
        std::vector<float> w = a.values;
        check(throws_invalid([&] { (void)rl::build::code_matrix(w, a.rows, a.columns, &shared, recipe); }), "a factor of another width is refused");
        check(throws_invalid([&] { (void)rl::build::make_factor(h, b.columns + 256U, recipe.damp); }), "moments of another width are refused");
    }
    // A routed expert: its own moments shrunk towards the pool; without rows of its own, the pool.
    {
        rl::build::Recipe recipe;
        recipe.bits = 4U;
        const auto own = make_moments(b.columns, 40U, 78U);
        const double tau = rl::calib::cone_tau(b.columns);
        const auto with_rows = rl::build::make_factor(rl::build::cone_moments(own, 40U, h, b.columns, tau, recipe.damp), b.columns, 0.0);
        const auto without = rl::build::make_factor(rl::build::cone_moments({}, 0U, h, b.columns, tau, recipe.damp), b.columns, 0.0);
        std::vector<float> w1 = b.values, w2 = b.values, w3 = b.values;
        const auto cone = rl::build::code_matrix(w1, b.rows, b.columns, &with_rows, recipe);
        const auto pool = rl::build::code_matrix(w2, b.rows, b.columns, &without, recipe);
        const auto plain = rl::build::code_matrix(w3, b.rows, b.columns, static_cast<const rl::calib::Factor*>(nullptr), recipe);
        check(cone.calibrated && pool.calibrated && cone.entry.payload != pool.entry.payload && pool.entry.payload != plain.entry.payload,
              "cone moments reach the coded bytes");
        check(cone.factor_identity_error < rl::calib::kIdentityBound && cone.relative_output_error > 0.0, "cone factor verified");
        // Unit mean diagonal plus the damp term, whatever the scale of the rows.
        double trace = 0.0;
        const auto shrunk = rl::build::cone_moments(own, 40U, h, b.columns, tau, recipe.damp);
        for (std::size_t i = 0; i < b.columns; ++i) trace += shrunk[i * b.columns + i];
        check(std::fabs(trace / static_cast<double>(b.columns) - (1.0 + recipe.damp)) < 1e-9, "cone moments: unit mean diagonal plus damp");
    }
    // The calibration identity covers the input, the cone and every coder option that reaches the bytes.
    {
        const wei::Digest256 statistics = checkpoint_identity();
        const rl::build::Recipe base;
        const auto id = rl::build::calibration_identity(statistics, "x", base);
        const rl::build::Cone cone{"pool", 128.0}, other_pool{"pool2", 128.0}, other_tau{"pool", 512.0};
        const auto with_cone = rl::build::calibration_identity(statistics, "x", base, &cone);
        bool distinct = !(id == rl::build::calibration_identity(statistics, "y", base)) && !(id == with_cone) &&
                        !(with_cone == rl::build::calibration_identity(statistics, "x", base, &other_pool)) &&
                        !(with_cone == rl::build::calibration_identity(statistics, "x", base, &other_tau));
        for (unsigned option = 0; option < 7U; ++option) {
            rl::build::Recipe changed = base;
            if (option == 0U) changed.options.joint_tiers = false;
            if (option == 1U) changed.options.scale_points = 1U;
            if (option == 2U) changed.options.rtn_guard = false;
            if (option == 3U) changed.options.cd_sweeps = 5U;
            if (option == 4U) changed.damp = 0.01;
            if (option == 5U) changed.iso_var = 0.75;
            if (option == 6U) changed.options.frozen_guard = false;
            distinct = distinct && !(id == rl::build::calibration_identity(statistics, "x", changed));
        }
        rl::build::Recipe threads = base;
        threads.threads = 7U;
        check(distinct && id == rl::build::calibration_identity(statistics, "x", threads),
              "calibration identity: input, cone and coder options change it, the thread count does not");
    }
    const auto plain = code(b, 6U, 2U);
    check(one.entry.payload != plain.entry.payload, "moments reach the bytes");
    check(one.relative_output_error > 0.0 && one.relative_output_error < 0.004, "calibrated output error");
    // The same rows coded with iso-var move only the row scales.
    {
        std::vector<float> w = b.values;
        rl::build::Recipe recipe;
        recipe.bits = 6U;
        recipe.iso_var = 0.75;
        const auto iso = rl::build::code_matrix(w, b.rows, b.columns, {}, recipe);
        const std::size_t scales = b.rows * 4U;
        check(std::equal(iso.entry.payload.begin() + static_cast<std::ptrdiff_t>(scales), iso.entry.payload.end(),
                         plain.entry.payload.begin() + static_cast<std::ptrdiff_t>(scales)),
              "iso-var leaves the tiles");
        check(iso.iso_var_mean_factor > 0.99 && iso.iso_var_mean_factor < 1.05, "iso-var factor near one");
    }
    check(throws_invalid([&] {
              std::vector<float> w(b.rows * 200U, 0.5F);
              (void)rl::build::code_matrix(w, b.rows, 200U, {}, {});
          }),
          "width outside the format refused");
    check(throws_invalid([&] {
              std::vector<float> w = b.values;
              w[3] = std::numeric_limits<float>::infinity();
              (void)rl::build::code_matrix(w, b.rows, b.columns, {}, {});
          }),
          "non-finite weight refused");
    check(throws_invalid([&] {
              std::vector<float> w = b.values;
              (void)rl::build::code_matrix(w, b.rows, b.columns, std::vector<double>(7U, 1.0), {});
          }),
          "moments of another width refused");
    // Calibration identity: every recipe value that reaches the bytes moves it.
    const wei::Digest256 statistics = checkpoint_identity();
    rl::build::Recipe r;
    const auto base = rl::build::calibration_identity(statistics, "layer0.input", r);
    check(base == rl::build::calibration_identity(statistics, "layer0.input", r) && !(base == wei::Digest256{}), "calibration identity repeats");
    auto changed = [&](auto&& edit) {
        rl::build::Recipe other;
        edit(other);
        return !(rl::build::calibration_identity(statistics, "layer0.input", other) == base);
    };
    check(changed([](auto& x) { x.bits = 4U; }) && changed([](auto& x) { x.damp = 0.01; }) &&
              changed([](auto& x) { x.options.feedback = false; }) && changed([](auto& x) { x.options.refit = false; }) &&
              changed([](auto& x) { x.options.cd_sweeps = 1U; }) && changed([](auto& x) { x.iso_var = 0.75; }),
          "calibration identity covers the recipe");
    check(!(rl::build::calibration_identity(statistics, "layer1.input", r) == base), "calibration identity covers the input");
    rl::build::Recipe threads;
    threads.threads = 9U;
    check(rl::build::calibration_identity(statistics, "layer0.input", threads) == base, "calibration identity ignores threads");
}

void test_pack(const std::string& dir, const SourceMatrix& a, const SourceMatrix& b) {
    const auto checkpoint = checkpoint_identity();
    const auto path = dir + "/mixed.pack", path6 = dir + "/lut6.pack";
    const auto coded4 = code(a, 4U, 2U), coded6 = code(b, 6U, 2U);
    std::string why;
    check(write_pack(path, {{"blk.0.dense.weight", "dense", &a, coded4}, {"output.weight", "head", &b, coded6}}, &why), "write mixed pack");
    if (!why.empty()) std::cerr << why << '\n';
    check(write_pack(path6, {{"output.weight", "head", &b, coded6}}), "write lut6 pack");

    // The loader the engines use for their existing storages never admits these entries.
    wei::LowbitPack native;
    const auto refused = wei::LowbitPack::open(path, checkpoint, native);
    check(!refused && refused.code == wei::Error::unsupported_arithmetic, "LowbitPack::open refuses a rot-lut pack");

    std::shared_ptr<const wei::LowbitPack> pack, pack6;
    rl::PackSummary summary, summary6;
    const auto opened = rl::open_pack(path, checkpoint, pack, summary);
    check(static_cast<bool>(opened), "open mixed pack");
    if (!opened) {
        std::cerr << opened.detail << '\n';
        return;
    }
    check(summary.identity == rl::kMixedIdentity && summary.lut4_entries == 1U && summary.lut6_entries == 1U &&
              summary.first_gate == "turbo" && summary.weights == a.rows * a.columns + b.rows * b.columns &&
              summary.payload_bytes == coded4.entry.payload.size() + coded6.entry.payload.size(),
          "mixed pack summary");
    check(summary.tag.size() == summary.identity.size() + 17U && summary.tag.starts_with(summary.identity + "@"), "pack tag");
    check(static_cast<bool>(rl::open_pack(path6, checkpoint, pack6, summary6)) && summary6.identity == rl::kLut6Identity &&
              summary6.first_gate == "fast" && summary6.lut4_entries == 0U,
          "a 6-bit pack names the 6-bit identity and the FAST gate");
    check(!(pack->identity() == pack6->identity()) && summary.tag != summary6.tag, "distinct packs, distinct tags");

    // Pinned identity, checkpoint binding.
    std::shared_ptr<const wei::LowbitPack> other;
    rl::PackSummary ignored;
    const auto pinned = pack->identity();
    check(static_cast<bool>(rl::open_pack(path, checkpoint, other, ignored, &pinned)), "pinned identity admitted");
    const auto wrong_pin = rl::open_pack(path, checkpoint, other, ignored, &pack6->identity());
    check(!wrong_pin && wrong_pin.code == wei::Error::stale_source && !other, "another pinned identity refused");
    wei::Digest256 elsewhere = checkpoint;
    elsewhere.bytes[0] ^= 1U;
    const auto stale = rl::open_pack(path, elsewhere, other, ignored);
    check(!stale && stale.code == wei::Error::stale_source, "another checkpoint refused");

    // Entries.
    rl::PackMatrix m4, m6;
    check(static_cast<bool>(rl::bind_matrix(*pack, "blk.0.dense.weight", a.source, m4)), "bind lut4 entry against its source");
    check(static_cast<bool>(rl::bind_matrix(*pack, "output.weight", m6)), "bind lut6 entry");
    check(m4.bits == 4U && m4.rows == a.rows && m4.columns == a.columns && m4.role == "dense" && m6.bits == 6U && m6.role == "head",
          "entry description");
    check(m4.tiles.data() == m4.row_scales.data() + m4.row_scales.size() &&
              (reinterpret_cast<std::uintptr_t>(m4.tiles.data()) & 3U) == 0U &&
              (reinterpret_cast<std::uintptr_t>(m6.tiles.data()) & 3U) == 0U,
          "tiles follow the row scales, 4-byte aligned");
    check(m4.row_scales.size() + m4.tiles.size() == coded4.entry.payload.size() &&
              std::memcmp(m4.row_scales.data(), coded4.entry.payload.data(), coded4.entry.payload.size()) == 0 &&
              m4.header == coded4.entry.header && m4.source == a.digest && m4.calibration == wei::Digest256{},
          "mapped entry == coded bytes");
    const auto wrong_source = rl::bind_matrix(*pack, "blk.0.dense.weight", b.source, m4);
    check(!wrong_source && m4.tensor.empty(), "an entry does not bind to another source");
    rl::PackMatrix missing;
    check(!rl::bind_matrix(*pack, "no.such.tensor", missing), "unknown tensor refused");
    check(throws_invalid([&] { (void)m6.image<4>(); }), "image of the other width refused");

    // The pack image evaluates as the coder's image: lane schedule == tensor schedule on the mapped bytes.
    const auto image = m6.image<6>();
    check(image.rows == b.rows && image.columns == b.columns && image.tiles.size() == m6.tiles.size(), "host image of an entry");
    std::vector<float> x(8U * b.columns);
    std::mt19937 rng(5U);
    std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
    for (auto& v : x) v = dist(rng);
    strix::core::iu4r::rotate_rows(x.data(), 8U, b.columns);
    const auto activations = rl::pack_activations(x.data(), 8U, b.columns);
    std::vector<float> tile(256U, 0.0F);
    rl::reference_tile16(image, 0U, activations, 0U, tile.data());
    bool same = true;
    for (std::size_t m = 0; m < 8U; ++m)
        for (std::size_t n = 0; n < std::min<std::size_t>(16U, b.rows); ++n) {
            const float lane = rl::reference_dot_lanes(image, n, activations, m);
            same = same && std::memcmp(&lane, &tile[m * 16U + n], sizeof(float)) == 0;
        }
    check(same, "pack image: lane schedule == tensor schedule, bit for bit");
    // The stored image reproduces the source matrix within the coded error (rotated basis).
    {
        std::vector<float> w = b.values, q(b.columns);
        strix::core::iu4r::rotate_rows(w.data(), b.rows, b.columns);
        double error = 0.0, energy = 0.0;
        for (std::size_t r = 0; r < b.rows; ++r) {
            image.dequantise_row(r, q.data());
            for (std::size_t j = 0; j < b.columns; ++j) {
                const double d = static_cast<double>(q[j]) - static_cast<double>(w[r * b.columns + j]);
                error += d * d;
                energy += static_cast<double>(w[r * b.columns + j]) * static_cast<double>(w[r * b.columns + j]);
            }
        }
        check(std::fabs(error / energy - coded6.relative_weight_error) < 1e-9, "pack image error == coder's report");
    }

    // Refused entries: the writer applies the same rules as the reader.
    const auto refused_write = [&](const char* name, auto&& edit) {
        Planned item{"t", "dense", &a, coded4};
        edit(item);
        std::string reason;
        const auto file = dir + "/" + name;
        const bool written = write_pack(file, {item}, &reason);
        std::error_code ec;
        std::filesystem::remove_all(file + ".writing", ec);
        return !written && !reason.empty();
    };
    check(refused_write("bad-table.pack", [](Planned& p) { p.coded.entry.header[9] = p.coded.entry.header[8]; }), "writer refuses a bad table");
    check(refused_write("bad-size.pack", [](Planned& p) { p.coded.entry.header.push_back(0U); }), "writer refuses a header of another size");
    check(refused_write("no-header.pack", [](Planned& p) { p.coded.entry.header.clear(); }), "writer refuses a missing header");
    check(refused_write("short.pack", [](Planned& p) { p.coded.entry.payload.pop_back(); }), "writer refuses a short payload");
    check(refused_write("width.pack", [](Planned& p) { p.coded.bits = 6U; }), "writer refuses a header of the other width");

    // A coder label that is not the identity, and a legacy container, are not rot-lut packs.
    const auto labelled = dir + "/label.pack";
    check(write_pack(labelled, {{"t", "dense", &a, coded4, {}, "clip-rtn-fixed@1"}}), "write an entry with a foreign coder label");
    const auto foreign = rl::open_pack(labelled, checkpoint, other, ignored);
    check(!foreign && foreign.code == wei::Error::unsupported_arithmetic, "foreign coder label refused");
    {
        const auto legacy = dir + "/legacy.pack";
        wei::LowbitPackWriter writer(checkpoint);
        auto copy = coded4;
        writer.add("t", wei::kRotLut4G32WeightStorage, a.rows, a.columns, a.digest, std::move(copy.entry.payload), std::nullopt, {},
                   std::move(copy.entry.header));
        check(static_cast<bool>(writer.write(legacy)), "write a legacy container");
        wei::LowbitPack inspected;
        check(static_cast<bool>(wei::LowbitPack::inspect(legacy, inspected)) && inspected.entries().size() == 1U &&
                  inspected.entries()[0].rot_lut_header == coded4.entry.header && !inspected.entries()[0].sp_header,
              "legacy container round-trips the tensor header");
        const auto not_checked = rl::open_pack(legacy, checkpoint, other, ignored);
        check(!not_checked && not_checked.code == wei::Error::unsupported_arithmetic, "legacy container is not a rot-lut pack");
        rl::PackMatrix m;
        check(!rl::bind_matrix(inspected, "t", m), "no matrix binds from a legacy container");
    }
    // A pack that also holds another storage is not a rot-lut pack.
    {
        const auto shared = dir + "/shared.pack";
        const std::string_view names[] = {"t", "u"};
        wei::LowbitPackWriter writer(checkpoint, shared, names, wei::PackVersion::checked);
        auto copy = coded4;
        rl::build::add_matrix(writer, "t", "dense", a.digest, {}, std::move(copy));
        writer.add("u", wei::kQ4G64WeightStorage, 1U, 128U, a.digest, std::vector<std::uint8_t>(68U, 0U), std::nullopt,
                   {"dense", "clip-rtn-fixed@1", {}});
        check(static_cast<bool>(writer.finish()), "write a pack of two storage families");
        const auto two = rl::open_pack(shared, checkpoint, other, ignored);
        check(!two && two.code == wei::Error::unsupported_arithmetic, "a pack with another storage is not a rot-lut pack");
    }

    // A row scale that is not finite passes the container (its digest is right) and is refused at binding.
    {
        auto broken = coded4;
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(broken.entry.payload.data() + 4U, &nan, sizeof nan);
        const auto file = dir + "/nan.pack";
        check(write_pack(file, {{"t", "dense", &a, broken}}), "write an entry with a NaN row scale");
        std::shared_ptr<const wei::LowbitPack> p;
        rl::PackMatrix m;
        check(static_cast<bool>(rl::open_pack(file, checkpoint, p, ignored)), "index of that pack opens");
        const auto bound = p ? rl::bind_matrix(*p, "t", m) : wei::Status{wei::Error::malformed, {}};
        check(!bound && bound.code == wei::Error::malformed && m.tensor.empty(), "NaN row scale refused at binding");
    }

    // Changed bytes: the whole-file digest and the entry digest both see them.
    {
        const auto file = dir + "/tampered.pack";
        std::filesystem::copy_file(path6, file);
        {
            std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(static_cast<std::streamoff>(pack6->entries()[0].offset + 9U));
            const char flip = static_cast<char>(coded6.entry.payload[9] ^ 0x10U);
            f.write(&flip, 1);
        }
        check(static_cast<bool>(rl::open_pack(file, checkpoint, other, ignored, nullptr, true)) &&
                  !other->verify_identity(), "local open defers whole-file verification");
        check(!rl::open_pack(file, checkpoint, other, ignored, &pinned, true), "local open still checks a pin");
        const auto tampered = rl::open_pack(file, checkpoint, other, ignored, nullptr, false);
        check(!tampered && tampered.code == wei::Error::stale_source, "changed payload refused by the pack digest");
        wei::LowbitPack raw;
        rl::PackMatrix m;
        check(static_cast<bool>(wei::LowbitPack::open_host(file, checkpoint, raw)), "index of the changed file still parses");
        const auto bound = rl::bind_matrix(raw, "output.weight", m);
        check(!bound && bound.code == wei::Error::stale_source, "changed payload refused by the entry digest");
    }
}

}  // namespace

int main() {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("strix-rot-lut-pack-tests-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    try {
        const auto a = make_source(37U, 512U, 11U), b = make_source(19U, 256U, 12U);
        test_registration();
        test_header_rules();
        test_coding_hook(a, b);
        test_pack(dir.string(), a, b);
    } catch (const std::exception& e) {
        ++failures;
        std::cerr << "FAIL: exception: " << e.what() << '\n';
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::puts("rot-lut pack host tests: ok");
    return 0;
}
