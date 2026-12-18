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
//
// Pair entries (rot-lut325, width word kPairBits; rot-lut275, kPair275Bits; the PairFormat traits below).
// code_plain_pair_matrix<P>(w, rows, columns) is the plain fixed-table coder (code_pair_matrix: the rot-lut325 one).
// The overload that takes a factor is the calibrated one (strix/weight/host_rot_lut_pair_calib.hpp): the same bytes
// layout and decoder, the codes chosen against the output error under the input's moments, with the recipe's
// feedback, refit and cd_sweeps. Its factor is make_pair_factor (the H64 basis of the pair formats, not the H256 one
// of make_factor); cone_moments is the same statement for both. calibration_identity covers a pair entry through
// recipe.bits and the pair coder's generation word. The overload that takes a cuda_pack::PairCalibDevice codes on that
// device (strix/weight/rot_lut_pack_cuda.hpp) with the same bytes, the same CodedMatrix numbers and the same
// exceptions; so do the plain CUDA and HIP coders, whose error sums pair_coded_matrix_of_sums (pair_coded_matrix_of_result)
// takes instead of decoding the image again.
// Home: shared (host packing).
#include "core/iu4r.hpp"
#include "core/sha256.hpp"
#include "strix/core/rot_lut_pair_fit.hpp"
#include "strix/weight/host_rot_lut_calib.hpp"
#include "strix/weight/host_rot_lut_pair_calib.hpp"
#include "strix/weight/rot_lut_pack.hpp"
#include "strix/weight/rot_lut_pack_cuda.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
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
    bool act_order = true;               // pair formats: sort 64-col blocks by descending tr(H'_gg) before LDLQ
    bool cuda_fast = false;              // pair formats: --cuda-fast (GPU FP64 factor + FP32 FFMA coder)
};

struct CodedMatrix {
    unsigned bits = 0;
    std::size_t rows = 0, columns = 0;
    EncodedMatrix entry;
    std::vector<int> table;              // the fitted magnitudes
    bool calibrated = false;             // moments were given
    double relative_weight_error = 0.0;  // sum |q - w|^2 / sum |w|^2 over the matrix (rotated basis)
    double relative_output_error = std::numeric_limits<double>::quiet_NaN();  // the same under the moments
    // A calibrated pair entry: the relative output error of the plain coder under the same moments (the control).
    double plain_output_error = std::numeric_limits<double>::quiet_NaN();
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
                                        std::size_t columns, double tau, double damp,
                                        calib::ConeTarget target = calib::ConeTarget::pooled) {
    return calib::shrink_cone_moments(own, own_rows, pooled, columns, tau, damp, target);
}

// The same shrinkage with an explicit Kish effective sample size `effective_rows` = (sum g^2)^2 / (sum g^4).
inline std::vector<double> cone_moments_effective(const std::vector<double>& own, double effective_rows,
                                                  const std::vector<double>& pooled, std::size_t columns, double tau, double damp,
                                                  calib::ConeTarget target = calib::ConeTarget::pooled) {
    return calib::shrink_cone_moments_effective(own, effective_rows, pooled, columns, tau, damp, target);
}

// The same shrinkage directly from packed float32 lower-triangle moments (MomentLayout::packed_lower) with Kish n_eff.
inline std::vector<double> cone_moments_packed(std::span<const float> own_packed, double effective_rows,
                                               std::span<const float> pooled_packed, std::size_t columns, double tau, double damp,
                                               calib::ConeTarget target = calib::ConeTarget::pooled) {
    return calib::shrink_cone_moments_packed(own_packed, effective_rows, pooled_packed, columns, tau, damp, target);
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

// The cone of a routed expert's entry: the pooled input its own moments were shrunk towards (or empty/self-diag for
// own-diagonal shrinkage on down_proj/w2), the strength and the target.
struct Cone {
    std::string_view pooled_input;
    double tau = 0.0;
    calib::ConeTarget target = calib::ConeTarget::pooled;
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
    if (pair_width(recipe.bits)) {
        // A pair entry: the generation of the calibrated pair coder (block-64 act_order, weighted multi-scale feedback seed,
        // exact group descent, sweeps).
        constexpr std::string_view pair_tag = "strix-rot-lut-pair-calibration@2";
        hash.update(pair_tag.data(), pair_tag.size());
        number(recipe.act_order ? 1U : 0U);
        if (recipe.cuda_fast) {
            constexpr std::string_view fast_tag = "cuda-fast-f32@1";
            hash.update(fast_tag.data(), fast_tag.size());
        }
    }
    number(cone ? 1U : 0U);
    if (cone) {
        number(cone->pooled_input.size());
        hash.update(cone->pooled_input.data(), cone->pooled_input.size());
        number(std::bit_cast<std::uint64_t>(cone->tau));
        if (cone->target != calib::ConeTarget::pooled) number(static_cast<std::uint64_t>(cone->target));
    }
    return {hash.finish()};
}

// The pair formats as the coding hooks below and the calibrated coder (pair_calib::code_rows) read them.
struct PairFormat325 {
    using Shape = core::rot_lut325::Shape;
    using Group = core::rot_lut325::Group;
    static constexpr unsigned kBits = kPairBits, kPairCodes = core::rot_lut325::kPairCodes;
    static constexpr double kSeedRms = core::rot_lut325::PairCodebook::kSeedRms;
    static constexpr cuda_pack::PairDeviceFormat kDevice = cuda_pack::PairDeviceFormat::rot_lut325;
    static constexpr std::string_view kName = "rot-lut325";
    static constexpr int level_x(unsigned code) { return core::rot_lut325::level_x(code); }
    static constexpr int level_y(unsigned code) { return core::rot_lut325::level_y(code); }
    static Group quantize_rotated(std::span<const float, core::rot_lut_pair::kGroup> x) { return core::rot_lut325::quantize_rotated(x); }
    static Group encode(const core::rot_lut_pair::Pairs& pairs) { return core::rot_lut325::encode(pairs); }
    static core::rot_lut_pair::Pairs decode(const Group& group) { return core::rot_lut325::decode(group); }
    static std::vector<std::uint8_t> image(Shape shape, std::span<const Group> groups) {
        const auto tiles = core::rot_lut325::pack_groups(shape, groups);
        const auto bytes = core::rot_lut325::bytes(tiles);
        return {bytes.begin(), bytes.end()};
    }
    // The plain fixed-table image of a matrix in the source basis.
    static std::vector<std::uint8_t> plain(Shape shape, std::span<const float> w) {
        const auto tiles = core::rot_lut325::pack(shape, w);
        const auto bytes = core::rot_lut325::bytes(tiles);
        return {bytes.begin(), bytes.end()};
    }
    static void unpack(std::span<const std::uint8_t> payload, std::span<float> out) { core::rot_lut325::View::open(payload).unpack(out); }
};
struct PairFormat275 {
    using Shape = core::rot_lut275::Shape;
    using Group = core::rot_lut275::Group;
    static constexpr unsigned kBits = kPair275Bits, kPairCodes = core::rot_lut275::kPairCodes;
    static constexpr double kSeedRms = core::rot_lut275::PairCodebook::kSeedRms;
    static constexpr cuda_pack::PairDeviceFormat kDevice = cuda_pack::PairDeviceFormat::rot_lut275;
    static constexpr std::string_view kName = "rot-lut275";
    static constexpr int level_x(unsigned code) { return core::rot_lut275::level_x(code); }
    static constexpr int level_y(unsigned code) { return core::rot_lut275::level_y(code); }
    static Group quantize_rotated(std::span<const float, core::rot_lut_pair::kGroup> x) { return core::rot_lut275::quantize_rotated(x); }
    static Group encode(const core::rot_lut_pair::Pairs& pairs) { return core::rot_lut275::encode(pairs); }
    static core::rot_lut_pair::Pairs decode(const Group& group) { return core::rot_lut275::decode(group); }
    static std::vector<std::uint8_t> image(Shape shape, std::span<const Group> groups) {
        const auto tiles = core::rot_lut275::pack_groups(shape, groups);
        const auto bytes = core::rot_lut275::bytes(tiles);
        return {bytes.begin(), bytes.end()};
    }
    // The plain fixed-table image of a matrix in the source basis.
    static std::vector<std::uint8_t> plain(Shape shape, std::span<const float> w) {
        const auto tiles = core::rot_lut275::pack(shape, w);
        const auto bytes = core::rot_lut275::bytes(tiles);
        return {bytes.begin(), bytes.end()};
    }
    static void unpack(std::span<const std::uint8_t> payload, std::span<float> out) { core::rot_lut275::View::open(payload).unpack(out); }
};
struct PairFormat225 {
    using Shape = core::rot_lut225::Shape;
    using Group = core::rot_lut225::Group;
    static constexpr unsigned kBits = kPair225Bits, kPairCodes = core::rot_lut225::kPairCodes;
    static constexpr double kSeedRms = core::rot_lut225::PairCodebook::kSeedRms;
    static constexpr cuda_pack::PairDeviceFormat kDevice = cuda_pack::PairDeviceFormat::rot_lut225;
    static constexpr std::string_view kName = "rot-lut225";
    static constexpr int level_x(unsigned code) { return core::rot_lut225::level_x(code); }
    static constexpr int level_y(unsigned code) { return core::rot_lut225::level_y(code); }
    static Group quantize_rotated(std::span<const float, core::rot_lut_pair::kGroup> x) { return core::rot_lut225::quantize_rotated(x); }
    static Group encode(const core::rot_lut_pair::Pairs& pairs) { return core::rot_lut225::encode(pairs); }
    static core::rot_lut_pair::Pairs decode(const Group& group) { return core::rot_lut225::decode(group); }
    static std::vector<std::uint8_t> image(Shape shape, std::span<const Group> groups) {
        const auto tiles = core::rot_lut225::pack_groups(shape, groups);
        const auto bytes = core::rot_lut225::bytes(tiles);
        return {bytes.begin(), bytes.end()};
    }
    static std::vector<std::uint8_t> plain(Shape shape, std::span<const float> w) {
        const auto tiles = core::rot_lut225::pack(shape, w);
        const auto bytes = core::rot_lut225::bytes(tiles);
        return {bytes.begin(), bytes.end()};
    }
    static void unpack(std::span<const std::uint8_t> payload, std::span<float> out) { core::rot_lut225::View::open(payload).unpack(out); }
};

// The CodedMatrix of a finished pair image of w (the format's pack bytes from any coder, e.g. the optional CUDA / HIP
// coders of strix/weight/rot_lut_pack_cuda.hpp, rot_lut_pack_hip.hpp). relative_weight_error is measured on the
// decoded weights in the source basis: per group in FP64 (rot_lut_pair::fit::group_error), the groups of a row added
// in order, then the rows in order, so a device coder that returns those sums reports the same bits without a host
// decode.
inline CodedMatrix pair_coded_matrix_of_sums(unsigned bits, std::size_t rows, std::size_t columns,
                                             std::vector<std::uint8_t> payload, double error, double energy) {
    CodedMatrix out;
    out.bits = bits;
    out.rows = rows;
    out.columns = columns;
    out.entry.payload = std::move(payload);
    out.relative_weight_error = energy > 0.0 ? error / energy : 0.0;
    return out;
}
template <class P>
inline CodedMatrix pair_coded_matrix_of(std::span<const float> w, std::size_t rows, std::size_t columns,
                                        std::vector<std::uint8_t> payload) {
    namespace fit = core::rot_lut_pair::fit;
    std::vector<float> decoded(w.size());
    P::unpack(payload, decoded);
    double error = 0.0, energy = 0.0;
    for (std::size_t row = 0; row < rows; ++row) {
        double row_error = 0.0, row_energy = 0.0;
        for (std::size_t i = row * columns; i < (row + 1U) * columns; i += core::rot_lut_pair::kGroup) {
            const auto group = fit::group_error(w.data() + i, decoded.data() + i);
            row_error += group.error;
            row_energy += group.energy;
        }
        error += row_error;
        energy += row_energy;
    }
    return pair_coded_matrix_of_sums(P::kBits, rows, columns, std::move(payload), error, energy);
}
inline CodedMatrix pair_coded_matrix(std::span<const float> w, std::size_t rows, std::size_t columns,
                                     std::vector<std::uint8_t> payload) {
    return pair_coded_matrix_of<PairFormat325>(w, rows, columns, std::move(payload));
}
// The entry of a device coder's result (strix/weight/rot_lut_pack_device.hpp) of width `bits`: its own error sums when
// it returned them, otherwise the image measured here.
inline CodedMatrix pair_coded_matrix_of_result(unsigned bits, std::span<const float> w, std::size_t rows, std::size_t columns,
                                               device_pack::PairCoderResult&& coded) {
    if (coded.has_error_sums)
        return pair_coded_matrix_of_sums(bits, rows, columns, std::move(coded.payload), coded.weight_error, coded.weight_energy);
    return bits == kPair225Bits ? pair_coded_matrix_of<PairFormat225>(w, rows, columns, std::move(coded.payload))
         : bits == kPair275Bits ? pair_coded_matrix_of<PairFormat275>(w, rows, columns, std::move(coded.payload))
                                : pair_coded_matrix_of<PairFormat325>(w, rows, columns, std::move(coded.payload));
}

// A plain pair entry of a [rows, columns] matrix: the fixed-table H64 pair coder of the format, one matrix per entry.
// The coder is a pure function of the matrix (no statistics, no options, one thread), so many matrices code side by
// side and the bytes never depend on the job count.
template <class P>
inline CodedMatrix code_plain_pair_matrix(std::span<const float> w, std::size_t rows, std::size_t columns) {
    if (rows == 0U || rows > UINT32_MAX || columns > UINT32_MAX || w.size() != rows * columns)
        throw std::invalid_argument(std::string(P::kName) + " pack: bad matrix size");
    const typename P::Shape shape{static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(columns), 1U};
    if (shape.bytes() == 0U)
        throw std::invalid_argument(std::string(P::kName) + " pack: a matrix needs complete 64-column groups and tiles (K % 64 == 0, "
                                    "rows a multiple of the rows one tile spans)");
    return pair_coded_matrix_of<P>(w, rows, columns, P::plain(shape, w));
}
// The rot-lut325 entry (rot_lut_pack.hpp, width word kPairBits).
inline CodedMatrix code_pair_matrix(std::span<const float> w, std::size_t rows, std::size_t columns) {
    return code_plain_pair_matrix<PairFormat325>(w, rows, columns);
}

// The verified inverse factor of an input's moments for a pair entry: the moments (columns x columns, lower triangle
// filled, source basis) in the H64 basis of the pair formats. damp as make_factor; act_order sorts 64-col blocks by
// descending tr(H'_gg) before Reverse-Cholesky.
inline calib::Factor make_pair_factor(std::vector<double> moments, std::size_t columns, double damp, unsigned threads = 1U,
                                      bool act_order = true) {
    return pair_calib::make_factor(std::move(moments), columns, damp, threads, act_order);
}

// A calibrated pair entry of a [rows, columns] matrix in the source basis, coded against `factor` (make_pair_factor).
// The output error never exceeds the plain coder's under the same moments (CodedMatrix::plain_output_error is that
// control). recipe.options.feedback, refit and cd_sweeps apply; recipe.threads never changes the bytes.
namespace detail {
template <class P>
typename P::Shape calibrated_pair_shape(std::span<const float> w, std::size_t rows, std::size_t columns, const calib::Factor& factor) {
    if (rows == 0U || rows > UINT32_MAX || columns > UINT32_MAX || w.size() != rows * columns)
        throw std::invalid_argument(std::string(P::kName) + " pack: bad matrix size");
    const typename P::Shape shape{static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(columns), 1U};
    if (shape.bytes() == 0U)
        throw std::invalid_argument(std::string(P::kName) + " pack: a matrix needs complete 64-column groups and tiles");
    if (factor.k != columns) throw std::invalid_argument(std::string(P::kName) + " pack: factor width");
    return shape;
}
}  // namespace detail

template <class P>
inline CodedMatrix code_pair_matrix(std::span<const float> w, std::size_t rows, std::size_t columns, const calib::Factor& factor,
                                    const Recipe& recipe) {
    namespace pair = core::rot_lut_pair;
    const auto shape = detail::calibrated_pair_shape<P>(w, rows, columns, factor);
    std::vector<float> rotated(w.begin(), w.end());
    for (const float v : rotated)
        if (!std::isfinite(v)) throw std::invalid_argument(std::string(P::kName) + " pack: non-finite source weight");
    for (std::size_t i = 0; i < rotated.size(); i += pair::kGroup)
        pair::rotate(std::span<float, pair::kGroup>(rotated.data() + i, pair::kGroup));
    pair_calib::MatrixResult result;
    const auto groups = pair_calib::code_rows<P>(rotated.data(), rows, factor, recipe.options, recipe.threads, &result);
    CodedMatrix out;
    out.bits = P::kBits;
    out.rows = rows;
    out.columns = columns;
    out.calibrated = true;
    out.entry.payload = P::image(shape, groups);
    out.relative_weight_error = result.weight_energy > 0.0 ? result.weight_error / result.weight_energy : 0.0;
    out.relative_output_error = result.output_energy > 0.0 ? result.output_error / result.output_energy : 0.0;
    out.plain_output_error = result.output_energy > 0.0 ? result.plain_output_error / result.output_energy : 0.0;
    out.factor_identity_error = factor.identity_error;
    return out;
}

// The same entry coded on a CUDA device (cuda_pack::PairCalibDevice, which keeps `factor` resident for the next matrix
// that passes it): the bytes and every number of the CodedMatrix above. recipe.threads only computes the factor's
// block metrics on the host when the factor changes.
template <class P>
inline CodedMatrix code_pair_matrix(cuda_pack::PairCalibDevice& device, std::span<const float> w, std::size_t rows, std::size_t columns,
                                    const std::shared_ptr<const calib::Factor>& factor, const Recipe& recipe) {
    namespace pair = core::rot_lut_pair;
    if (!factor) throw std::invalid_argument(std::string(P::kName) + " pack: no factor");
    const auto shape = detail::calibrated_pair_shape<P>(w, rows, columns, *factor);
    for (const float v : w)  // the host overload's first refusal, before any device work
        if (!std::isfinite(v)) throw std::invalid_argument(std::string(P::kName) + " pack: non-finite source weight");
    cuda_pack::PairCalibRows coded;
    device.code_rows(P::kDevice, w, rows, factor, recipe.options.feedback, recipe.options.refit, recipe.options.cd_sweeps, coded,
                     recipe.threads);
    std::vector<typename P::Group> groups(coded.scales.size());
    for (std::size_t g = 0; g < groups.size(); ++g) {
        pair::Pairs pairs;
        for (unsigned p = 0; p < pair::kPairs; ++p) pairs.code[p] = coded.codes[g * pair::kPairs + p];
        pairs.scale = coded.scales[g];
        groups[g] = P::encode(pairs);
    }
    CodedMatrix out;
    out.bits = P::kBits;
    out.rows = rows;
    out.columns = columns;
    out.calibrated = true;
    out.entry.payload = P::image(shape, groups);
    out.relative_weight_error = coded.weight_energy > 0.0 ? coded.weight_error / coded.weight_energy : 0.0;
    out.relative_output_error = coded.output_energy > 0.0 ? coded.output_error / coded.output_energy : 0.0;
    out.plain_output_error = coded.output_energy > 0.0 ? coded.plain_output_error / coded.output_energy : 0.0;
    out.factor_identity_error = factor->identity_error;
    return out;
}

// Fast CUDA calibrated coder (--cuda-fast): codes against a factor built and resident on the GPU via
// PairCalibDevice::bind_moments_gpu().
template <class P>
inline CodedMatrix code_pair_matrix_resident(cuda_pack::PairCalibDevice& device, std::span<const float> w, std::size_t rows,
                                             std::size_t columns, double factor_identity_error, const Recipe& recipe) {
    namespace pair = core::rot_lut_pair;
    if (rows == 0U || rows > UINT32_MAX || columns > UINT32_MAX || w.size() != rows * columns)
        throw std::invalid_argument(std::string(P::kName) + " pack: bad matrix size");
    const typename P::Shape shape{static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(columns), 1U};
    if (shape.bytes() == 0U)
        throw std::invalid_argument(std::string(P::kName) + " pack: a matrix needs complete 64-column groups and tiles");
    for (const float v : w)
        if (!std::isfinite(v)) throw std::invalid_argument(std::string(P::kName) + " pack: non-finite source weight");
    cuda_pack::PairCalibRows coded;
    device.code_rows_resident(P::kDevice, w, rows, columns, recipe.options.feedback, recipe.options.refit, recipe.options.cd_sweeps, coded);
    std::vector<typename P::Group> groups(coded.scales.size());
    for (std::size_t g = 0; g < groups.size(); ++g) {
        pair::Pairs pairs;
        for (unsigned p = 0; p < pair::kPairs; ++p) pairs.code[p] = coded.codes[g * pair::kPairs + p];
        pairs.scale = coded.scales[g];
        groups[g] = P::encode(pairs);
    }
    CodedMatrix out;
    out.bits = P::kBits;
    out.rows = rows;
    out.columns = columns;
    out.calibrated = true;
    out.entry.payload = P::image(shape, groups);
    out.relative_weight_error = coded.weight_energy > 0.0 ? coded.weight_error / coded.weight_energy : 0.0;
    out.relative_output_error = coded.output_energy > 0.0 ? coded.output_error / coded.output_energy : 0.0;
    out.plain_output_error = coded.output_energy > 0.0 ? coded.plain_output_error / coded.output_energy : 0.0;
    out.factor_identity_error = factor_identity_error;
    return out;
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
