#pragma once
// Coding hook of a rot-lut pack (strix/weight/rot_lut_pack.hpp): one source matrix at a time through the calibrated
// coder of strix/weight/host_rot_lut_calib.hpp into an entry of a streaming LowbitPackWriter. Host only, any model.
//
// code_matrix takes the source rows in their own basis (FP32, exact widening of the checkpoint values) and, when
// given, the second moments of the matrix's input rows in that same basis; it rotates both (W' = W R^T,
// H' = R H R^T, iu4r-h256-v1), fits the level table, codes the rows and returns the entry bytes with the errors of the
// stored image. The bytes depend on the inputs and the recipe only: never on the thread count, the instruction set
// or the order in which a pack's matrices are coded (host_rot_lut_calib.hpp; every including target builds with
// contraction off). One matrix is resident at a time, so a pack of any size is written in the memory of its
// largest matrix.
//
// The inverse factor of an input's moments depends on the moments and the damping only, and costs O(K^3): matrices
// that read the same input (the q, k and v projections of a layer, the gate and up of an MLP) share one. make_factor
// builds it and the code_matrix overload that takes a factor codes against it; the bytes are those of the overload
// that takes the moments.
// A routed expert codes against its own squared-gate moments shrunk towards the bank's pooled moments
// (calib::shrink_cone_moments, the statement calib::RoutedConeMoments accumulates for): cone_moments takes both from a
// statistics file's layout.
//
// calibration_identity is the calibration digest of an entry: zero for a matrix coded without statistics, otherwise
// the hash of the statistics file digest, the input name, the cone (pooled input and tau) when there is one, and every
// recipe value that reaches the bytes. Its tag names the coder generation: @2 is the coder with the start-scale
// search, the nearest-level guard, the joint tier refit, the weighted table fit and the bounded iso-var correction.
// Home: shared (host packing).
#include "core/iu4r.hpp"
#include "core/sha256.hpp"
#include "strix/weight/host_rot_lut_calib.hpp"
#include "strix/weight/rot_lut_pack.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::weight::rot_lut::build {

struct Recipe {
    unsigned bits = 6U;                  // 4 or 6
    calib::Options options{};
    double damp = calib::kDefaultDamp;   // relative damping of the moments
    std::optional<double> iso_var{};     // output-variance correction of the row scales (the vocabulary head)
    unsigned threads = 1U;               // never changes the bytes
};

struct CodedMatrix {
    unsigned bits = 0;
    std::size_t rows = 0, columns = 0;
    EncodedMatrix entry;
    std::vector<int> table;              // the fitted magnitudes
    bool calibrated = false;             // moments were given
    double relative_weight_error = 0.0;  // sum |q - w|^2 / sum |w|^2 over the matrix (rotated basis)
    double relative_output_error = std::numeric_limits<double>::quiet_NaN();  // the same under the moments
    double factor_identity_error = std::numeric_limits<double>::quiet_NaN();
    double iso_var_mean_factor = 1.0;
    [[nodiscard]] double bits_per_weight() const noexcept {
        return static_cast<double>(entry.payload.size()) * 8.0 / static_cast<double>(rows * columns);
    }
};

namespace detail {

template <unsigned Bits>
CodedMatrix code(const float* w_rot, std::size_t n, std::size_t k, const calib::Factor* factor, const Recipe& recipe) {
    const double* h = factor ? factor->h.data() : nullptr;
    // The table is fitted under the input energies the coder weighs its errors with.
    std::vector<double> diagonal(factor ? k : 0U);
    for (std::size_t j = 0; j < diagonal.size(); ++j) diagonal[j] = factor->h[j * k + j];
    const auto header = calib::fit_table<Bits>(w_rot, n, k, 6U, calib::kTableSampleRows, factor ? diagonal.data() : nullptr, recipe.threads);
    auto image = calib::quantise<Bits>(w_rot, n, k, header, factor, nullptr, recipe.options, recipe.threads);
    CodedMatrix out;
    out.bits = Bits;
    out.rows = n;
    out.columns = k;
    out.calibrated = factor != nullptr;
    if (recipe.iso_var) out.iso_var_mean_factor = calib::iso_var_head(image, w_rot, h, *recipe.iso_var, recipe.threads);
    std::vector<double> weight_error(n), weight_energy(n), output_error(factor ? n : 0U), output_energy(factor ? n : 0U);
    calib::parallel_for(n, recipe.threads, [&](std::size_t row) {
        std::vector<float> q(k);
        const std::vector<float> zero(k, 0.0F);
        image.dequantise_row(row, q.data());
        weight_error[row] = calib::output_error(w_rot + row * k, q.data(), k, nullptr);
        weight_energy[row] = calib::output_error(zero.data(), w_rot + row * k, k, nullptr);
        if (h) {
            output_error[row] = calib::output_error(w_rot + row * k, q.data(), k, h);
            output_energy[row] = calib::output_error(zero.data(), w_rot + row * k, k, h);
        }
    });
    const auto ratio = [](const std::vector<double>& a, const std::vector<double>& b) {
        double x = 0.0, y = 0.0;
        for (const double v : a) x += v;
        for (const double v : b) y += v;
        return y > 0.0 ? x / y : 0.0;
    };
    out.relative_weight_error = ratio(weight_error, weight_energy);
    if (factor) {
        out.relative_output_error = ratio(output_error, output_energy);
        out.factor_identity_error = factor->identity_error;
    }
    for (unsigned i = 0; i < Storage<Bits>::levels; ++i) out.table.push_back(static_cast<int>(header.table[i]));
    out.entry = encode_entry(image);
    return out;
}

}  // namespace detail

// The verified inverse factor of an input's moments for this recipe. moments: columns x columns with the lower triangle
// filled (the layout of calib::InputMoments::h, full), in the source basis. damp: relative to the mean diagonal; 0 for
// moments that are already damped (cone_moments). Deterministic: the same factor for any thread count.
inline calib::Factor make_factor(std::vector<double> moments, std::size_t columns, double damp, unsigned threads = 1U) {
    if (!admits(columns) || moments.size() != columns * columns)
        throw std::invalid_argument("rot-lut pack: moments must be full, width x width");
    core::iu4r::rotate_moments(moments, columns);
    return calib::verified_inverse_factor(std::move(moments), columns, damp, threads);
}

// Moments of one routed expert for make_factor(..., damp = 0): the expert's own squared-gate moments over own_rows rows
// (empty: an expert that received none takes the pool) shrunk towards the pooled moments of the bank's input with
// strength tau, unit mean diagonal plus damp. Both full, lower triangle filled, source basis.
inline std::vector<double> cone_moments(const std::vector<double>& own, std::uint64_t own_rows, const std::vector<double>& pooled,
                                        std::size_t columns, double tau, double damp) {
    return calib::shrink_cone_moments(own, own_rows, pooled, columns, tau, damp);
}

// w: rows x columns in the source basis; rotated in place. factor: null for the plain squared error, or make_factor of
// the input's moments (its damping is the factor's own; recipe.damp is not read). Throws on a shape the format does not
// admit and on non-finite weights.
inline CodedMatrix code_matrix(std::vector<float>& w, std::size_t rows, std::size_t columns, const calib::Factor* factor,
                               const Recipe& recipe) {
    if (recipe.bits != 4U && recipe.bits != 6U) throw std::invalid_argument("rot-lut pack: bits must be 4 or 6");
    if (rows == 0U || rows > 0xffffffffU || columns > 0xffffffffU || !admits(columns) || w.size() != rows * columns)
        throw std::invalid_argument("rot-lut pack: rows > 0 and a width that is a positive multiple of 256");
    if (factor && factor->k != columns) throw std::invalid_argument("rot-lut pack: factor width");
    for (const float v : w)
        if (!std::isfinite(v)) throw std::invalid_argument("rot-lut pack: non-finite source weight");
    core::iu4r::rotate_rows(w.data(), rows, columns);
    return recipe.bits == 4U ? detail::code<4>(w.data(), rows, columns, factor, recipe)
                             : detail::code<6>(w.data(), rows, columns, factor, recipe);
}

// The same from the moments themselves: empty, or columns x columns with the lower triangle filled, in the source
// basis, damped by recipe.damp. Also throws when the inverse factor of the moments fails its identity check.
inline CodedMatrix code_matrix(std::vector<float>& w, std::size_t rows, std::size_t columns, std::vector<double> moments,
                               const Recipe& recipe) {
    if (!moments.empty() && moments.size() != columns * columns)
        throw std::invalid_argument("rot-lut pack: moments must be full, width x width");
    if (moments.empty()) return code_matrix(w, rows, columns, static_cast<const calib::Factor*>(nullptr), recipe);
    if (!admits(columns)) throw std::invalid_argument("rot-lut pack: rows > 0 and a width that is a positive multiple of 256");
    const calib::Factor factor = make_factor(std::move(moments), columns, recipe.damp, recipe.threads);
    return code_matrix(w, rows, columns, &factor, recipe);
}

// The cone of a routed expert's entry: the pooled input its own moments were shrunk towards, and the strength.
struct Cone {
    std::string_view pooled_input;
    double tau = 0.0;
};

// Calibration digest of an entry coded with statistics: `statistics` is the SHA-256 of the statistics file, `input` the
// name of the input whose moments were used and `cone` (optional) the pooled input and strength they were shrunk with.
inline Digest256 calibration_identity(const Digest256& statistics, std::string_view input, const Recipe& recipe,
                                      const Cone* cone = nullptr) {
    core::Sha256 hash;
    constexpr std::string_view tag = "strix-rot-lut-pack-calibration@2";
    hash.update(tag.data(), tag.size());
    hash.update(statistics.bytes.data(), statistics.bytes.size());
    const auto number = [&hash](std::uint64_t v) {
        std::uint8_t bytes[8];
        for (unsigned i = 0; i < 8U; ++i) bytes[i] = static_cast<std::uint8_t>(v >> (8U * i));
        hash.update(bytes, sizeof(bytes));
    };
    number(input.size());
    hash.update(input.data(), input.size());
    number(recipe.bits);
    number(std::bit_cast<std::uint64_t>(recipe.damp));
    number(recipe.options.feedback ? 1U : 0U);
    number(recipe.options.refit ? 1U : 0U);
    number(recipe.options.cd_sweeps);
    number(recipe.iso_var ? 1U : 0U);
    number(std::bit_cast<std::uint64_t>(recipe.iso_var.value_or(0.0)));
    number(recipe.options.joint_tiers ? 1U : 0U);
    number(recipe.options.scale_points);
    number(recipe.options.rtn_guard ? 1U : 0U);
    number(recipe.options.frozen_guard ? 1U : 0U);
    number(calib::kTableSampleRows);
    number(std::bit_cast<std::uint64_t>(calib::kIsoVarMin));
    number(std::bit_cast<std::uint64_t>(calib::kIsoVarMax));
    number(cone ? 1U : 0U);
    if (cone) {
        number(cone->pooled_input.size());
        hash.update(cone->pooled_input.data(), cone->pooled_input.size());
        number(std::bit_cast<std::uint64_t>(cone->tau));
    }
    return {hash.finish()};
}

// The CodedMatrix of a finished rot-lut325 image of w (rot_lut325::pack bytes from any coder, e.g. the optional CUDA
// coder of strix/weight/rot_lut_pack_cuda.hpp). relative_weight_error is measured on the decoded weights in the source
// basis.
inline CodedMatrix pair_coded_matrix(std::span<const float> w, std::size_t rows, std::size_t columns,
                                     std::vector<std::uint8_t> payload) {
    namespace pair = core::rot_lut325;
    CodedMatrix out;
    out.bits = kPairBits;
    out.rows = rows;
    out.columns = columns;
    out.entry.payload = std::move(payload);
    std::vector<float> decoded(w.size());
    pair::View::open(out.entry.payload).unpack(decoded);
    double error = 0.0, energy = 0.0;
    for (std::size_t i = 0; i < w.size(); ++i) {
        const double d = static_cast<double>(decoded[i]) - static_cast<double>(w[i]);
        error += d * d;
        energy += static_cast<double>(w[i]) * static_cast<double>(w[i]);
    }
    out.relative_weight_error = energy > 0.0 ? error / energy : 0.0;
    return out;
}

// A rot-lut325 entry (rot_lut_pack.hpp, width word kPairBits) of a plain [rows, columns] matrix: the fixed-table H64
// pair coder of strix/core/rot_lut325.hpp, one matrix per entry. The coder is a pure function of the matrix (no
// statistics, no options, one thread), so many matrices code side by side and the bytes never depend on the job
// count.
inline CodedMatrix code_pair_matrix(std::span<const float> w, std::size_t rows, std::size_t columns) {
    namespace pair = core::rot_lut325;
    if (rows == 0U || rows > UINT32_MAX || columns > UINT32_MAX || w.size() != rows * columns)
        throw std::invalid_argument("rot-lut325 pack: bad matrix size");
    const pair::Shape shape{static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(columns), 1U};
    if (shape.bytes() == 0U)
        throw std::invalid_argument("rot-lut325 pack: a matrix needs complete 64-column groups and tiles (K % 64 == 0, rows a "
                                    "multiple of the rows one tile spans)");
    const pair::Image image = pair::pack(shape, w);
    const auto tiles = pair::bytes(image);
    return pair_coded_matrix(w, rows, columns, std::vector<std::uint8_t>(tiles.begin(), tiles.end()));
}

// Appends a coded matrix to a streaming checked pack. `source`: the PackMatrixSource digest of the matrix the rows
// came from; `calibration`: zero, or calibration_identity. The coder label is the numerical identity of the width.
inline void add_matrix(LowbitPackWriter& writer, std::string tensor, std::string role, const Digest256& source,
                       const Digest256& calibration, CodedMatrix&& coded) {
    PackCoding coding{std::move(role), std::string(identity_of(coded.bits)), calibration};
    writer.add(std::move(tensor), storage_of(coded.bits), coded.rows, coded.columns, source, std::move(coded.entry.payload),
               std::nullopt, std::move(coding), std::move(coded.entry.header));
}

}  // namespace strix::weight::rot_lut::build
