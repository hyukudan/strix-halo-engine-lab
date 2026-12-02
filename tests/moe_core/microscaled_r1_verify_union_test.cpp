#include "moe_core/microscaled_grouped_decode.hpp"
#include "route_replay.hpp"
#include "verify_union_reference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <span>
#include <vector>

namespace {
namespace eu = strix::moe::expert_union;
namespace r1 = strix::moe_core::microscaled_r1;
namespace packed = strix::weight::microscaled;
namespace sf = strix::weight::scalar_float;

constexpr unsigned kExperts = 128U, kTopK = 8U, kRows = eu::max_rows, kHidden = 128U, kFfn = 64U, kLanes = 32U;
using Route = std::array<unsigned, kRows * kTopK>;

// Fixed route replay with mixed overlap, unsorted slot order and an expert present at every width.
constexpr Route route_tape{
    94U,  2U, 10U,  6U, 78U, 111U,  48U, 19U,
    11U, 94U,  5U, 78U, 22U,  48U,   9U,  2U,
    32U,  6U, 15U, 20U, 94U,  48U, 127U,  5U,
     7U,  2U, 94U,  9U, 23U, 111U,  10U,  5U,
    21U, 16U, 24U, 15U, 78U,  94U,  11U, 19U,
    94U, 15U, 17U,  6U, 10U,  20U,   2U,  3U,
     2U,  4U, 23U, 94U,  7U,  78U,  60U, 14U,
    90U, 14U, 20U, 48U, 19U,   6U,  60U, 94U,
};

void require(bool ok, const char* message) {
    if (ok) return;
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
}

void grouped_tile_capacity() {
    namespace grouped = strix::moe_core::grouped_decode;
    static_assert(grouped::slices(0U, 0U) == 0U);
    static_assert(grouped::slices(32U, 0U) == 1U);
    static_assert(grouped::slices(17U, 16U) == 2U);
    static_assert(grouped::slices(0U, 16U) == 0U);
    static_assert(grouped::slices(16U, 16U) == 1U);
    static_assert(grouped::slices(32U, 16U) == 2U);
    static_assert(grouped::slices(~0U, 1U) == ~0U);
    static_assert(grouped::tile_capacity(0U, kTopK, kExperts) == 0U);
    static_assert(grouped::tile_capacity(512U, kTopK, kExperts) == 383U);
    std::mt19937 rng(9143U);
    for (unsigned rows : {8U, 16U, 32U, 64U, 512U}) {
        for (unsigned occupied : {1U, 3U, 17U, kExperts}) {
            std::vector<unsigned> counts(kExperts);
            for (unsigned assignment = 0; assignment < rows * kTopK; ++assignment)
                ++counts[rng() % occupied];
            unsigned tiles = 0U;
            for (unsigned count : counts) tiles += grouped::slices(count, grouped::kTileAssignments);
            require(tiles <= grouped::tile_capacity(rows, kTopK, kExperts), "grouped plan capacity");
        }
    }
}

void serial_activation_scratch() {
    constexpr unsigned rows = 2U, row_codes = kTopK * kFfn;
    constexpr std::uint16_t sentinel = 0x7654U;
    constexpr std::array<std::uint16_t, rows> codes{0x3f80U, 0x4000U};
    std::array<unsigned, rows * kTopK> ids{};
    std::array<float, rows * kTopK> weights{};
    std::array<float, rows * kHidden> input{}, output{};
    std::array<std::uint16_t, rows * row_codes> activation{}, expected{};
    const r1::Args batch{nullptr, ids.data(), weights.data(), nullptr, input.data(), activation.data(), output.data(),
                         kExperts, kHidden, kFfn, 0.0F, 0.0F};

    // Model one launch's gate/up stores and down read. Distinct BF16 codes make overwritten rows visible.
    const auto run_serial = [&](auto slice) {
        activation.fill(sentinel);
        output.fill(0.0F);
        for (unsigned row = 0; row < rows; ++row) {
            const auto part = slice(batch, row);
            std::fill_n(part.activation, row_codes, codes[row]);
            part.output[0] = sf::u2f(std::uint32_t{part.activation[0]} << 16U);
        }
    };
    for (unsigned row = 0; row < rows; ++row) std::fill_n(expected.data() + row * row_codes, row_codes, codes[row]);

    run_serial(r1::rows_chunk<kTopK>);
    const auto reused_output = output;
    require(activation.front() == codes.back() && activation[row_codes] == sentinel && activation != expected,
            "legacy serial scratch did not reproduce the overwritten activation and untouched row");

    run_serial(strix::test::verify_reference_row<kTopK>);
    require(activation == expected, "serial activation snapshot does not match the union layout");
    require(output == reused_output, "row-local serial scratch changed the output");
}

template <packed::MatrixFormat Format>
struct Matrix {
    using Operand = packed::PackedOperand<Format>;
    static constexpr unsigned values_per_byte = Operand::kNvfp4 ? 2U : 1U;
    std::vector<std::uint8_t> codes, scales;

    Matrix(unsigned rows, unsigned columns, std::mt19937& rng)
        : codes(std::size_t{rows} * columns / values_per_byte),
          scales(std::size_t{rows} * columns / Operand::kBlockColumns) {
        for (auto& c : codes) {
            c = static_cast<std::uint8_t>(rng());
            if constexpr (!Operand::kNvfp4) {
                if ((c & 0x7fU) == 0x7fU) c ^= 1U;
            }
        }
        for (auto& s : scales)
            s = static_cast<std::uint8_t>(Operand::kNvfp4 ? 0x30U + rng() % 16U : 118U + rng() % 16U);
    }

    Operand operand(unsigned rows, unsigned columns, packed::RowOrder order) const {
        return {{codes.data(), scales.data(), rows, columns, Operand::kNvfp4 ? 0.03125F : 1.0F, order}};
    }
};

// A panel is decoded once and every participating input keeps its own FP32 lane accumulators and butterfly.
template <packed::MatrixFormat Format>
void project(const Matrix<Format>& matrix, unsigned width, unsigned columns, packed::RowOrder order, unsigned lane_chunk,
             const std::uint16_t* const* inputs, float* const* outputs, unsigned count, std::size_t& bytes) {
    using Operand = typename Matrix<Format>::Operand;
    constexpr unsigned ratio = Matrix<Format>::values_per_byte;
    const auto operand = matrix.operand(columns, width, order);
    bytes += matrix.codes.size() + matrix.scales.size();
    for (unsigned col = 0; col < columns; ++col) {
        const auto address = operand.tile16_address(col, 0U);
        std::array<std::array<float, kLanes>, kRows> sum{};
        for (unsigned k = 0; k < width; k += 2U) {
            const auto scale = Operand::decode_scale(address.scale_code[k / Operand::kBlockColumns]);
            const auto pair = operand.decode_pair(address.codes + k / ratio, scale);
            const float lo = sf::u2f(pair << 16U), hi = sf::u2f(pair & 0xffff0000U);
            const unsigned lane = k / lane_chunk % kLanes;
            for (unsigned n = 0; n < count; ++n) {
                auto& acc = sum[n][lane];
                acc = std::fma(lo, sf::u2f(std::uint32_t{inputs[n][k]} << 16U), acc);
                acc = std::fma(hi, sf::u2f(std::uint32_t{inputs[n][k + 1U]} << 16U), acc);
            }
        }
        for (unsigned n = 0; n < count; ++n) {
            for (unsigned stride = kLanes / 2U; stride != 0U; stride /= 2U) {
                for (unsigned i = 0; i < stride; ++i) sum[n][i] += sum[n][i + stride];
            }
            outputs[n][col] = sum[n][0];
        }
    }
}

template <packed::MatrixFormat Format>
struct Expert {
    Matrix<Format> gate_up, down;
    explicit Expert(std::mt19937& rng) : gate_up(2U * kFfn, kHidden, rng), down(kHidden, kFfn, rng) {}
};

struct Result {
    std::array<std::array<std::uint16_t, kFfn>, kRows * kTopK> activation{};
    std::array<std::array<float, kHidden>, kRows> output{};
    std::size_t bytes{};
};

struct Math {
    static float exp(float x) { return std::exp(x); }
    static float tanh(float x) { return std::tanh(x); }
};

template <packed::MatrixFormat Format>
Result evaluate(const std::vector<Expert<Format>>& experts, std::span<const unsigned> ids,
                std::span<const float> route_weights, unsigned rows, unsigned lane_chunk, bool use_union) {
    std::mt19937 rng(173U);
    std::uniform_real_distribution<float> values(-1.0F, 1.0F);
    std::array<std::array<std::uint16_t, kHidden>, kRows> input{};
    for (auto& row : input)
        for (auto& x : row) x = sf::bf16_encode(values(rng));
    std::array<std::array<float, kHidden>, kRows * kTopK> terms{};
    const strix::moe::SoftcappedSwiglu<Math> activate{4.0F, 25.0F};
    Result result;
    const auto run = [&](const eu::Entry& entry) {
        const auto& expert = experts[entry.expert];
        std::array<unsigned, kRows> chosen{};
        std::array<const std::uint16_t*, kRows> inputs{};
        std::array<float*, kRows> outputs{};
        std::array<std::array<float, 2U * kFfn>, kRows> pair{};
        unsigned count = 0;
        for (unsigned row = 0; row < rows; ++row) {
            if (entry.slot[row] == eu::no_slot) continue;
            chosen[count] = row * kTopK + entry.slot[row];
            inputs[count] = input[row].data();
            outputs[count] = pair[count].data();
            ++count;
        }
        project(expert.gate_up, kHidden, 2U * kFfn, packed::RowOrder::interleaved_halves, lane_chunk,
                inputs.data(), outputs.data(), count, result.bytes);
        for (unsigned i = 0; i < count; ++i) {
            auto& activation = result.activation[chosen[i]];
            for (unsigned col = 0; col < kFfn; ++col)
                activation[col] = sf::bf16_encode(activate(sf::bf16_round(pair[i][col]), sf::bf16_round(pair[i][kFfn + col])));
            inputs[i] = activation.data();
            outputs[i] = terms[chosen[i]].data();
        }
        project(expert.down, kFfn, kHidden, packed::RowOrder::contiguous, lane_chunk,
                inputs.data(), outputs.data(), count, result.bytes);
    };
    if (use_union) {
        for (const auto& reference : eu::build(ids, rows, kTopK, kExperts)) {
            const auto entry = eu::collect_entry(ids.data(), reference.expert, rows, kTopK);
            require(std::memcmp(&entry, &reference, sizeof(entry)) == 0, "plan entry differs");
            unsigned mask[(kRows * kTopK + 31U) / 32U];
            eu::assignment_mask<kTopK>(entry, mask);
            for (unsigned a = 0; a < rows * kTopK; ++a)
                require(((mask[a / 32U] >> (a % 32U)) & 1U) == unsigned(ids[a] == entry.expert),
                        "assignment omitted or added");
            run(entry);
        }
    } else {
        for (unsigned row = 0; row < rows; ++row) {
            for (unsigned slot = 0; slot < kTopK; ++slot) {
                eu::Entry entry{ids[row * kTopK + slot], {}};
                std::fill_n(entry.slot, kRows, eu::no_slot);
                entry.slot[row] = static_cast<std::uint8_t>(slot);
                run(entry);
            }
        }
    }
    for (unsigned row = 0; row < rows; ++row) {
        std::array<unsigned, kTopK> order{};
        std::iota(order.begin(), order.end(), row * kTopK);
        std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) { return ids[a] < ids[b]; });
        for (unsigned a : order) {
            for (unsigned col = 0; col < kHidden; ++col)
                result.output[row][col] += route_weights[a] * sf::bf16_round(terms[a][col]);
        }
        for (float& x : result.output[row]) x = sf::bf16_round(x);
    }
    return result;
}

template <packed::MatrixFormat Format>
void exact(const char* name, std::span<const strix::test::RouteSample> recorded) {
    std::mt19937 rng(76U);
    std::vector<Expert<Format>> bank;
    for (unsigned i = 0; i < kExperts; ++i) bank.emplace_back(rng);
    const auto& expert = bank.front();
    const auto expert_bytes = expert.gate_up.codes.size() + expert.gate_up.scales.size() +
                              expert.down.codes.size() + expert.down.scales.size();
    const unsigned hip_chunk = packed::PackedOperand<Format>::kNvfp4 ? 32U : 16U;
    const auto check = [&](const char* source, std::span<const unsigned> ids, std::span<const float> weights, unsigned rows) {
        const auto distinct = eu::build(ids, rows, kTopK, kExperts).size();
        for (unsigned lane_chunk : {2U, hip_chunk}) {
            const auto single = evaluate(bank, ids, weights, rows, lane_chunk, false);
            const auto plan = evaluate(bank, ids, weights, rows, lane_chunk, true);
            require(single.activation == plan.activation, "BF16 activation differs from serial");
            require(std::memcmp(&single.output, &plan.output, sizeof(plan.output)) == 0, "output differs from serial");
            require(single.bytes == rows * kTopK * expert_bytes, "serial bytes are not assignment bytes");
            require(plan.bytes == distinct * expert_bytes, "union bytes are not distinct expert bytes");
        }
        std::printf("ID %s %s R=%u EQUAL panels=%zu/%u bytes=%zu/%zu\n", source, name, rows, distinct, rows * kTopK,
                    distinct * expert_bytes, rows * kTopK * expert_bytes);
    };
    std::array<float, kRows * kTopK> weights{};
    std::uniform_real_distribution<float> draw_weight(0.03125F, 0.5F);
    for (float& w : weights) w = draw_weight(rng);
    for (unsigned rows = 2; rows <= kRows; ++rows)
        check("fixture", std::span(route_tape).first(rows * kTopK), weights, rows);
    for (const auto& record : recorded)
        if (record.rows > 1U) check("recorded", record.ids, record.weights, record.rows);
}

void panel_expectation() {
    constexpr unsigned trials = 16384U;
    std::mt19937 rng(401U);
    std::array<unsigned, kRows> total{};
    std::array<unsigned, kExperts> pool{};
    std::iota(pool.begin(), pool.end(), 0U);
    for (unsigned t = 0; t < trials; ++t) {
        Route ids{};
        std::array<bool, kExperts> seen{};
        unsigned distinct = 0;
        for (unsigned row = 0; row < kRows; ++row) {
            for (unsigned slot = 0; slot < kTopK; ++slot) {
                std::uniform_int_distribution<unsigned> choose(slot, kExperts - 1U);
                std::swap(pool[slot], pool[choose(rng)]);
                const unsigned id = pool[slot];
                ids[row * kTopK + slot] = id;
                distinct += !seen[id];
                seen[id] = true;
            }
            const unsigned rows = row + 1U;
            const auto plan = eu::build(std::span(ids).first(rows * kTopK), rows, kTopK, kExperts);
            require(plan.size() == distinct, "panel count differs from distinct expert count");
            total[row] += distinct;
        }
    }
    for (unsigned r = 1; r <= kRows; ++r) {
        const double expected = kExperts * (1.0 - std::pow(15.0 / 16.0, static_cast<double>(r)));
        const double actual = static_cast<double>(total[r - 1U]) / trials;
        require(std::abs(actual - expected) < 0.12, "mean panel count differs from the independent-route expectation");
        std::printf("PANELS R=%u mean=%.4f expected=%.4f\n", r, actual, expected);
    }
}
}  // namespace

int main(int argc, char** argv) try {
    grouped_tile_capacity();
    serial_activation_scratch();
    std::vector<strix::test::RouteSample> recorded;
    if (argc == 3 && std::strcmp(argv[1], "--routes") == 0) {
        recorded = strix::test::read_routes(argv[2], kExperts, kTopK, kRows, 16U);
        require(std::any_of(recorded.begin(), recorded.end(), [](const auto& sample) { return sample.rows > 1U; }),
                "no recorded verification windows");
    } else {
        require(argc == 1, "usage: [--routes FILE]");
    }
    exact<packed::MatrixFormat::nvfp4>("NVFP4", recorded);
    exact<packed::MatrixFormat::mxfp8>("MXFP8", recorded);
    panel_expectation();
    std::puts("RESULT PASS");
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\nRESULT FAIL\n", error.what());
    return 1;
}
